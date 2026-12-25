from __future__ import annotations

import hmac
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from typing import Any

from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy.engine import Engine
from unified_llm import Provider

from mitt_ai.agent.harness import AgentHarness
from mitt_ai.agent.orchestrator import MittOrchestrator
from mitt_ai.api.metrics_router import metrics_router
from mitt_ai.api.schemas import (
    ChatButton,
    ChatRequest,
    ChatResponse,
    ConfirmRequest,
    MemoryCreateRequest,
    MemoryResponse,
    ProfileResponse,
    ProfileUpdateRequest,
    ReminderCreateRequest,
    ReminderResponse,
    TaskCreateRequest,
    TaskResponse,
    TaskUpdateRequest,
)
from mitt_ai.core.config import Settings, get_settings
from mitt_ai.core.errors import MittAIError, UnauthorizedError
from mitt_ai.core.metrics import METRICS_REGISTRY
from mitt_ai.core.resilience import GracefulShutdownManager
from mitt_ai.core.security import RateLimiter, verify_jwt
from mitt_ai.db.session import (
    build_engine,
    build_session_factory,
    check_db_health,
    init_db,
    transaction_scope,
)
from mitt_ai.telegram.bot import TelegramBotService
from mitt_ai.telegram.transport import (
    FakeTelegramTransport,
    HttpxTelegramTransport,
    TelegramTransport,
)
from mitt_ai.telegram.ux import TelegramUXController


class HarnessRunRequest(ChatRequest):
    is_command: bool = False


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    provider: Provider | None = None,
    telegram_transport: TelegramTransport | None = None,
    initialize_schema: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()
    db_engine = engine or build_engine(cfg.database_url, echo=cfg.sql_echo)
    if initialize_schema:
        init_db(db_engine)
    session_factory = build_session_factory(db_engine)

    orchestrator = MittOrchestrator(cfg, provider=provider)
    transport: TelegramTransport
    if telegram_transport is not None:
        transport = telegram_transport
    elif cfg.telegram_bot_token:
        transport = HttpxTelegramTransport(cfg.telegram_bot_token)
    else:
        transport = FakeTelegramTransport()

    shutdown_manager = GracefulShutdownManager()
    harness = AgentHarness(
        cfg,
        session_factory=session_factory,
        provider=provider,
        profile_service=orchestrator.profiles,
        memory_service=orchestrator.memory,
        task_service=orchestrator.tasks,
        reminder_service=orchestrator.reminders,
        audit_service=orchestrator.audit,
    )
    ux_controller = TelegramUXController(transport, shutdown_manager=shutdown_manager)
    bot_service = TelegramBotService(
        cfg,
        transport=transport,
        orchestrator=orchestrator,
        ux_controller=ux_controller,
    )
    rate_limiter = RateLimiter(
        capacity=cfg.api_rate_limit_capacity,
        refill_per_sec=cfg.api_rate_limit_refill_per_sec,
    )

    app = FastAPI(title=cfg.app_name, version="0.1.0")
    app.state.settings = cfg
    app.state.engine = db_engine
    app.state.session_factory = session_factory
    app.state.orchestrator = orchestrator
    app.state.harness = harness
    app.state.shutdown_manager = shutdown_manager
    app.state.bot_service = bot_service
    app.state.telegram_transport = transport
    app.state.rate_limiter = rate_limiter

    app.include_router(metrics_router)

    @app.middleware("http")
    async def _record_request_metrics(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        route_obj = request.scope.get("route")
        route_path = getattr(route_obj, "path", request.url.path)
        METRICS_REGISTRY.record_request(str(route_path), response.status_code, elapsed)
        return response

    @app.exception_handler(MittAIError)
    async def _domain_error_handler(_request: Request, exc: MittAIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": str(exc)}},
        )

    def _resolve_api_user(
        authorization: str | None = Header(default=None),
        x_user_id: str | None = Header(default=None),
    ) -> str:
        external_id: str | None = None
        if authorization is not None:
            parts = authorization.strip().split(None, 1)
            if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
                raise UnauthorizedError("Invalid Authorization header.")
            claims = verify_jwt(
                parts[1].strip(),
                secret=cfg.jwt_secret,
                issuer=cfg.jwt_issuer,
            )
            external_id = str(claims["sub"]).strip()
        elif cfg.environment == "development" and x_user_id and x_user_id.strip():
            external_id = x_user_id.strip()
        else:
            if cfg.environment != "development":
                raise UnauthorizedError("Missing Bearer token.")
            raise UnauthorizedError("Missing Authorization or X-User-Id header.")

        rate_limiter.check(external_id)

        with transaction_scope(session_factory) as db:
            user = orchestrator.profiles.get_or_create_user(
                db,
                external_id=external_id,
                display_name=external_id,
                default_timezone=cfg.default_timezone,
            )
            return user.id

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "app": cfg.app_name}

    @app.get("/ready")
    def ready() -> JSONResponse:
        db_ok = check_db_health(db_engine)
        METRICS_REGISTRY.set_db_ready(db_ok)
        return JSONResponse(
            status_code=200 if db_ok else 503,
            content={"status": "ready" if db_ok else "unavailable", "database": db_ok},
        )

    @app.post("/api/v1/chat", response_model=ChatResponse)
    def chat(
        body: ChatRequest,
        user_id: str = Depends(_resolve_api_user),
    ) -> ChatResponse:
        with transaction_scope(session_factory) as db:
            res = orchestrator.handle_message(
                db,
                user_id=user_id,
                text=body.text,
                channel="api",
                session_id=body.session_id,
            )
            return ChatResponse(
                run_id=res.run_id,
                intent=res.intent.value,
                reply_text=res.reply_text,
                requires_confirmation=res.requires_confirmation,
                confirmation_id=res.confirmation_id,
                buttons=[
                    ChatButton(label=b.label, callback_data=b.callback_data) for b in res.buttons
                ],
            )

    @app.post("/api/v1/harness/run")
    def harness_run(
        body: HarnessRunRequest,
        user_id: str = Depends(_resolve_api_user),
    ) -> dict[str, Any]:
        with shutdown_manager.track_run(
            body.session_id or user_id,
            cancel_previous=False,
        ) as active_run:
            res = harness.run(
                user_id=user_id,
                text=body.text,
                channel="api",
                session_id=body.session_id,
                is_command=body.is_command,
                cancel_event=active_run.cancel_event,
                run_id=active_run.run_id,
            )
            return {
                "run_id": res.run_id,
                "state": res.state.value,
                "path": res.path.value,
                "intent": res.intent.value,
                "reply_text": res.reply_text,
                "requires_confirmation": res.requires_confirmation,
                "confirmation_id": res.confirmation_id,
                "metrics": asdict(res.metrics),
            }

    @app.get("/api/v1/profile", response_model=ProfileResponse)
    def get_profile(user_id: str = Depends(_resolve_api_user)) -> ProfileResponse:
        with transaction_scope(session_factory) as db:
            p = orchestrator.profiles.get_profile(db, user_id)
            return ProfileResponse(
                user_id=p.user_id,
                display_name=p.display_name,
                preferred_language=p.preferred_language,
                timezone=p.timezone,
                quiet_hours_start=p.quiet_hours_start,
                quiet_hours_end=p.quiet_hours_end,
                memory_consent=p.memory_consent,
            )

    @app.patch("/api/v1/profile", response_model=ProfileResponse)
    def update_profile(
        body: ProfileUpdateRequest,
        user_id: str = Depends(_resolve_api_user),
    ) -> ProfileResponse:
        with transaction_scope(session_factory) as db:
            p = orchestrator.profiles.update_profile(
                db,
                user_id,
                display_name=body.display_name,
                preferred_language=body.preferred_language,
                timezone_name=body.timezone,
                quiet_hours_start=body.quiet_hours_start,
                quiet_hours_end=body.quiet_hours_end,
                memory_consent=body.memory_consent,
            )
            return ProfileResponse(
                user_id=p.user_id,
                display_name=p.display_name,
                preferred_language=p.preferred_language,
                timezone=p.timezone,
                quiet_hours_start=p.quiet_hours_start,
                quiet_hours_end=p.quiet_hours_end,
                memory_consent=p.memory_consent,
            )

    @app.post("/api/v1/confirmations/{confirmation_id}/confirm", response_model=TaskResponse)
    def confirm_task(
        confirmation_id: str,
        body: ConfirmRequest,
        user_id: str = Depends(_resolve_api_user),
    ) -> TaskResponse:
        with transaction_scope(session_factory) as db:
            t = orchestrator.tasks.confirm_task_creation(
                db,
                user_id=user_id,
                confirmation_id=confirmation_id,
                idempotency_key=body.idempotency_key,
            )
            return TaskResponse(
                id=t.id,
                title=t.title,
                due_date=t.due_date,
                due_time=t.due_time,
                priority=t.priority,
                project=t.project,
                status=t.status,
                version=t.version,
            )

    @app.post("/api/v1/confirmations/{confirmation_id}/cancel")
    def cancel_confirmation(
        confirmation_id: str,
        user_id: str = Depends(_resolve_api_user),
    ) -> dict[str, str]:
        with transaction_scope(session_factory) as db:
            conf = orchestrator.tasks.cancel_confirmation(
                db, user_id=user_id, confirmation_id=confirmation_id
            )
            return {"id": conf.id, "status": conf.status}

    @app.get("/api/v1/tasks/paginated")
    def list_tasks_paginated(
        limit: int = 20,
        cursor: str | None = None,
        status: str | None = None,
        project: str | None = None,
        priority: str | None = None,
        user_id: str = Depends(_resolve_api_user),
    ) -> dict[str, Any]:
        with transaction_scope(session_factory) as db:
            page = orchestrator.tasks.list_tasks_paginated(
                db,
                user_id=user_id,
                limit=limit,
                cursor=cursor,
                status=status,
                project=project,
                priority=priority,
            )
            return {
                "items": [
                    {
                        "id": t.id,
                        "title": t.title,
                        "due_date": t.due_date,
                        "due_time": t.due_time,
                        "priority": t.priority,
                        "project": t.project,
                        "status": t.status,
                    }
                    for t in page.items
                ],
                "next_cursor": page.next_cursor,
                "has_more": page.has_more,
            }

    @app.get("/api/v1/tasks", response_model=list[TaskResponse])
    def list_tasks(
        status: str | None = None,
        due_date: str | None = None,
        project: str | None = None,
        user_id: str = Depends(_resolve_api_user),
    ) -> list[TaskResponse]:
        with transaction_scope(session_factory) as db:
            rows = orchestrator.tasks.list_tasks(
                db, user_id=user_id, status=status, due_date=due_date, project=project
            )
            return [
                TaskResponse(
                    id=t.id,
                    title=t.title,
                    due_date=t.due_date,
                    due_time=t.due_time,
                    priority=t.priority,
                    project=t.project,
                    status=t.status,
                    version=t.version,
                )
                for t in rows
            ]

    @app.post("/api/v1/tasks", response_model=TaskResponse, status_code=201)
    def create_task(
        body: TaskCreateRequest,
        user_id: str = Depends(_resolve_api_user),
    ) -> TaskResponse:
        with transaction_scope(session_factory) as db:
            t = orchestrator.tasks.create_task(
                db,
                user_id=user_id,
                title=body.title,
                due_date=body.due_date,
                due_time=body.due_time,
                priority=body.priority,
                project=body.project,
                idempotency_key=body.idempotency_key,
            )
            return TaskResponse(
                id=t.id,
                title=t.title,
                due_date=t.due_date,
                due_time=t.due_time,
                priority=t.priority,
                project=t.project,
                status=t.status,
                version=t.version,
            )

    @app.patch("/api/v1/tasks/{task_id}", response_model=TaskResponse)
    def update_task(
        task_id: str,
        body: TaskUpdateRequest,
        user_id: str = Depends(_resolve_api_user),
    ) -> TaskResponse:
        with transaction_scope(session_factory) as db:
            t = orchestrator.tasks.update_task(
                db,
                user_id=user_id,
                task_id=task_id,
                expected_version=body.expected_version,
                title=body.title,
                due_date=body.due_date,
                due_time=body.due_time,
                priority=body.priority,
                project=body.project,
            )
            return TaskResponse(
                id=t.id,
                title=t.title,
                due_date=t.due_date,
                due_time=t.due_time,
                priority=t.priority,
                project=t.project,
                status=t.status,
                version=t.version,
            )

    @app.post("/api/v1/tasks/{task_id}/complete", response_model=TaskResponse)
    def complete_task(
        task_id: str,
        user_id: str = Depends(_resolve_api_user),
    ) -> TaskResponse:
        with transaction_scope(session_factory) as db:
            t = orchestrator.tasks.complete_task(db, user_id=user_id, task_id=task_id)
            return TaskResponse(
                id=t.id,
                title=t.title,
                due_date=t.due_date,
                due_time=t.due_time,
                priority=t.priority,
                project=t.project,
                status=t.status,
                version=t.version,
            )

    @app.post("/api/v1/reminders", response_model=ReminderResponse, status_code=201)
    def create_reminder(
        body: ReminderCreateRequest,
        user_id: str = Depends(_resolve_api_user),
    ) -> ReminderResponse:
        with transaction_scope(session_factory) as db:
            p = orchestrator.profiles.get_profile(db, user_id)
            r = orchestrator.reminders.create_reminder(
                db,
                user_id=user_id,
                title=body.title,
                remind_at=body.remind_at,
                timezone_name=p.timezone,
                recurrence=body.recurrence,
                task_id=body.task_id,
            )
            return ReminderResponse(
                id=r.id,
                title=r.title,
                remind_at_utc=r.remind_at_utc,
                timezone=r.timezone,
                recurrence=r.recurrence,
                status=r.status,
            )

    @app.get("/api/v1/reminders", response_model=list[ReminderResponse])
    def list_reminders(user_id: str = Depends(_resolve_api_user)) -> list[ReminderResponse]:
        with transaction_scope(session_factory) as db:
            rows = orchestrator.reminders.list_reminders(db, user_id=user_id)
            return [
                ReminderResponse(
                    id=r.id,
                    title=r.title,
                    remind_at_utc=r.remind_at_utc,
                    timezone=r.timezone,
                    recurrence=r.recurrence,
                    status=r.status,
                )
                for r in rows
            ]

    @app.post("/api/v1/memories", response_model=MemoryResponse, status_code=201)
    def create_memory(
        body: MemoryCreateRequest,
        user_id: str = Depends(_resolve_api_user),
    ) -> MemoryResponse:
        with transaction_scope(session_factory) as db:
            m = orchestrator.memory.save_memory(
                db,
                user_id=user_id,
                category=body.category,
                key=body.key,
                content=body.content,
            )
            return MemoryResponse(id=m.id, category=m.category, key=m.key, content=m.content)

    @app.get("/api/v1/memories", response_model=list[MemoryResponse])
    def list_memories(user_id: str = Depends(_resolve_api_user)) -> list[MemoryResponse]:
        with transaction_scope(session_factory) as db:
            rows = orchestrator.memory.list_memories(db, user_id=user_id)
            return [
                MemoryResponse(id=m.id, category=m.category, key=m.key, content=m.content)
                for m in rows
            ]

    @app.post("/telegram/webhook")
    def telegram_webhook(
        update: dict[str, Any],
        x_telegram_bot_api_secret_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if cfg.telegram_webhook_secret and not hmac.compare_digest(
            x_telegram_bot_api_secret_token or "", cfg.telegram_webhook_secret
        ):
            raise UnauthorizedError("Invalid Telegram webhook secret.")
        with transaction_scope(session_factory) as db:
            return bot_service.handle_update(db, update)

    return app
