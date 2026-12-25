from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime, timedelta
from time import monotonic
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session
from unified_llm import (
    LLMClient,
    OfflineTestDoubleProvider,
    Provider,
    ProviderRequest,
    default_registry,
)

from mitt_ai.agent.context_retrieval import ContextRetriever
from mitt_ai.agent.emotion import assess_emotion
from mitt_ai.agent.state import AgentActionButton, AgentResult, IntentType
from mitt_ai.core.cache import ProfileSnapshot, ScopedTTLCache
from mitt_ai.core.config import Settings
from mitt_ai.core.errors import ValidationDomainError
from mitt_ai.core.logging import log_event
from mitt_ai.db.models import utcnow
from mitt_ai.services.audit_service import AuditService
from mitt_ai.services.memory_service import MemoryService
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.reminder_service import ReminderService
from mitt_ai.services.task_service import TaskService, extract_task_from_text

_REMINDER_RE = re.compile(
    r"\bremind me\s+(?:in\s+(\d+)\s*(?:min|mins|minutes?)|at\s+([01]?\d|2[0-3]):([0-5]\d))\s*(?:to\s+)?(.+)$",
    re.IGNORECASE,
)
_LIST_TASKS_RE = re.compile(
    r"\b(?:list|show|what are)\s+(?:my\s+)?tasks\b|បង្ហាញការងារ", re.IGNORECASE
)
_DAILY_PLAN_RE = re.compile(
    r"\b(?:plan my day|daily plan|what(?:'s| is) on my schedule|today(?:'s)? plan)\b|ផែនការថ្ងៃនេះ",
    re.IGNORECASE,
)
_FORGET_RE = re.compile(r"^\s*(?:forget|delete memory)\s+(.+)$", re.IGNORECASE)


class MittOrchestrator:
    """Bounded modular-monolith agent orchestrator with intent-driven context retrieval."""

    def __init__(
        self,
        settings: Settings,
        *,
        provider: Provider | None = None,
        profile_service: ProfileService | None = None,
        memory_service: MemoryService | None = None,
        task_service: TaskService | None = None,
        reminder_service: ReminderService | None = None,
        audit_service: AuditService | None = None,
        profile_cache: ScopedTTLCache[ProfileSnapshot] | None = None,
    ) -> None:
        self.settings = settings
        self.profile_cache = profile_cache or ScopedTTLCache[ProfileSnapshot](
            ttl_seconds=settings.profile_cache_ttl_seconds
        )
        self.audit = audit_service or AuditService()
        self.profiles = profile_service or ProfileService(cache=self.profile_cache)
        self.memory = memory_service or MemoryService(cache=self.profile_cache)
        self.tasks = task_service or TaskService(self.audit)
        self.reminders = reminder_service or ReminderService()
        self.retriever = ContextRetriever(
            settings,
            profiles=self.profiles,
            memory=self.memory,
            tasks=self.tasks,
            reminders=self.reminders,
        )
        self._provider = provider

    def _resolve_model_name(self) -> str:
        provider = self.settings.llm_provider.strip().lower()
        if provider == "openai":
            return self.settings.openai_model
        if provider == "anthropic":
            return self.settings.anthropic_model
        if provider == "gemini":
            return self.settings.gemini_model
        if provider == "openrouter":
            return self.settings.openrouter_model
        return "offline-test-double-v1"

    def _get_provider(self) -> Provider:
        if self._provider is not None:
            return self._provider
        if not self.settings.live_llm_enabled:
            return OfflineTestDoubleProvider()
        provider_name = self.settings.llm_provider.strip().lower()
        registry = default_registry()
        if provider_name == "openrouter":
            return registry.create(
                "openrouter",
                api_key=self.settings.openrouter_api_key,
                model=self.settings.openrouter_model,
                default_timeout_seconds=self.settings.per_call_timeout_seconds,
            )
        if provider_name == "openai":
            return registry.create(
                "openai",
                api_key=self.settings.openai_api_key,
                model=self.settings.openai_model,
                base_url=self.settings.openai_base_url,
                default_timeout_seconds=self.settings.per_call_timeout_seconds,
            )
        if provider_name == "anthropic":
            return registry.create(
                "anthropic",
                api_key=self.settings.anthropic_api_key,
                model=self.settings.anthropic_model,
                default_timeout_seconds=self.settings.per_call_timeout_seconds,
            )
        if provider_name == "gemini":
            return registry.create(
                "gemini",
                api_key=self.settings.gemini_api_key,
                model=self.settings.gemini_model,
                default_timeout_seconds=self.settings.per_call_timeout_seconds,
            )
        return registry.create("offline")

    def handle_message(
        self,
        db: Session,
        *,
        user_id: str,
        text: str,
        channel: str = "api",
        session_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> AgentResult:
        start = monotonic()
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        if not isinstance(text, str) or not text.strip():
            raise ValidationDomainError("Message must not be empty.")
        cleaned = text.strip()
        if len(cleaned) > self.settings.max_input_chars:
            raise ValidationDomainError(
                f"Message exceeds maximum length of {self.settings.max_input_chars} characters."
            )

        current_utc = (now_utc or utcnow()).astimezone(UTC)
        run_memo: dict[str, object] = {}
        profile = self.profiles.get_profile_snapshot(db, user_id)
        run_memo["profile"] = profile
        session = self.memory.get_or_create_session(
            db, user_id=user_id, channel=channel, session_id=session_id
        )
        emotion = assess_emotion(cleaned, preferred_language=profile.preferred_language)
        ack_prefix = f"{emotion.acknowledgement} " if emotion.acknowledgement else ""

        # 1. Explicit memory save ("Remember that ...")
        extracted_mem = self.memory.extract_explicit_memory(cleaned)
        if extracted_mem is not None:
            cat, key, content = extracted_mem
            if not profile.memory_consent:
                reply = f"{ack_prefix}Memory saving is currently turned off in your settings."
            else:
                item = self.memory.save_memory(
                    db, user_id=user_id, category=cat, key=key, content=content
                )
                reply = f'{ack_prefix}Saved to your memory ({item.category}): "{item.content}".'
            result = AgentResult(
                run_id=run_id, intent=IntentType.SAVE_MEMORY, reply_text=reply.strip()
            )
            self._finalize(db, session.id, user_id, cleaned, result, start)
            return result

        # 2. Explicit memory forget
        forget_match = _FORGET_RE.match(cleaned)
        if forget_match:
            target = forget_match.group(1).strip()
            removed = self.memory.delete_memory(
                db, user_id=user_id, query=target, delete_all=(target.lower() == "all")
            )
            reply = f"Removed {removed} memory item(s) matching '{target}'."
            result = AgentResult(run_id=run_id, intent=IntentType.FORGET_MEMORY, reply_text=reply)
            self._finalize(db, session.id, user_id, cleaned, result, start)
            return result

        # 3. Daily planning intent -> fetches ONLY today's tasks, overdue tasks, and upcoming reminders
        if _DAILY_PLAN_RE.search(cleaned):
            ctx = self.retriever.retrieve(
                db,
                user_id=user_id,
                intent=IntentType.DAILY_PLANNING,
                query_text=cleaned,
                session_id=session.id,
                now_utc=current_utc,
                run_memo=run_memo,
            )
            parts = [f"{ack_prefix}Daily plan ({profile.timezone}):".strip()]
            parts.append(f"- Today's tasks: {len(ctx.today_tasks)}")
            for t in ctx.today_tasks:
                parts.append(f"  * [{t.id}] {t.title}")
            parts.append(f"- Overdue tasks: {len(ctx.overdue_tasks)}")
            for t in ctx.overdue_tasks:
                parts.append(f"  * [{t.id}] {t.title} (due {t.due_date})")
            parts.append(f"- Upcoming reminders: {len(ctx.reminders)}")
            for r in ctx.reminders:
                parts.append(f"  * {r.title}")
            result = AgentResult(
                run_id=run_id,
                intent=IntentType.DAILY_PLANNING,
                reply_text="\n".join(parts),
                metadata={"slices_fetched": list(ctx.slices_fetched)},
            )
            self._finalize(db, session.id, user_id, cleaned, result, start)
            return result

        # 4. Reminder scheduling
        rem_match = _REMINDER_RE.search(cleaned)
        if rem_match:
            mins_s, hour_s, min_s, title = rem_match.groups()
            tz = ZoneInfo(profile.timezone)
            if mins_s:
                remind_at = current_utc + timedelta(minutes=int(mins_s))
            else:
                local_now = current_utc.astimezone(tz)
                candidate = local_now.replace(
                    hour=int(hour_s), minute=int(min_s), second=0, microsecond=0
                )
                if candidate <= local_now:
                    candidate += timedelta(days=1)
                remind_at = candidate.astimezone(UTC)
            rem = self.reminders.create_reminder(
                db,
                user_id=user_id,
                title=title.strip().rstrip(".?!"),
                remind_at=remind_at,
                timezone_name=profile.timezone,
            )
            local_str = rem.remind_at_utc.astimezone(tz).strftime("%Y-%m-%d %H:%M")
            reply = (
                f'{ack_prefix}Reminder scheduled: "{rem.title}" at {local_str} ({profile.timezone}).'
            )
            result = AgentResult(
                run_id=run_id,
                intent=IntentType.CREATE_REMINDER,
                reply_text=reply.strip(),
                metadata={"reminder_id": rem.id},
            )
            self._finalize(db, session.id, user_id, cleaned, result, start)
            return result

        # 5. Task listing intent -> uses projected bounded query (no SELECT *)
        if _LIST_TASKS_RE.search(cleaned):
            ctx = self.retriever.retrieve(
                db,
                user_id=user_id,
                intent=IntentType.LIST_TASKS,
                query_text=cleaned,
                session_id=session.id,
                now_utc=current_utc,
                run_memo=run_memo,
            )
            if not ctx.active_tasks:
                reply = f"{ack_prefix}You have no pending tasks."
            else:
                lines = [
                    f"- [{t.id}] {t.title}" + (f" (due {t.due_date})" if t.due_date else "")
                    for t in ctx.active_tasks
                ]
                reply = f"{ack_prefix}Your pending tasks:\n" + "\n".join(lines)
            result = AgentResult(
                run_id=run_id,
                intent=IntentType.LIST_TASKS,
                reply_text=reply.strip(),
                metadata={"slices_fetched": list(ctx.slices_fetched)},
            )
            self._finalize(db, session.id, user_id, cleaned, result, start)
            return result

        # 6. Listening-only emotional check BEFORE task extraction
        if (
            emotion.mode == "listening"
            and extract_task_from_text(
                cleaned, now_utc=current_utc, timezone_name=profile.timezone
            )
            is None
        ):
            reply = (
                emotion.acknowledgement
                or "I'm here to listen whenever you want to talk—no pressure to plan anything."
            )
            result = AgentResult(
                run_id=run_id,
                intent=IntentType.EMOTIONAL_LISTENING,
                reply_text=reply,
            )
            self._finalize(db, session.id, user_id, cleaned, result, start)
            return result

        # 7. Natural-language task extraction -> ALWAYS two-phase confirmation
        draft = extract_task_from_text(
            cleaned, now_utc=current_utc, timezone_name=profile.timezone
        )
        if draft is not None and not re.search(
            r"\b(?:just want to talk|just venting|no tasks?)\b", cleaned, re.IGNORECASE
        ):
            conf = self.tasks.create_confirmation(
                db,
                user_id=user_id,
                action_type="create_task",
                payload=draft.to_payload(),
                ttl_seconds=self.settings.confirmation_ttl_seconds,
                now_utc=current_utc,
            )
            due_part = f" on {draft.due_date}" if draft.due_date else ""
            time_part = f" at {draft.due_time}" if draft.due_time else ""
            prio_part = f" [priority: {draft.priority}]" if draft.priority else ""
            reply = (
                f'{ack_prefix}I drafted a task: "{draft.title}"{due_part}{time_part}{prio_part}. '
                "Would you like me to save it?"
            ).strip()
            result = AgentResult(
                run_id=run_id,
                intent=IntentType.CREATE_TASK,
                reply_text=reply,
                requires_confirmation=True,
                confirmation_id=conf.id,
                buttons=(
                    AgentActionButton(label="Confirm", callback_data=f"confirm:{conf.id}"),
                    AgentActionButton(label="Cancel", callback_data=f"cancel:{conf.id}"),
                ),
                metadata={"draft": draft.to_payload()},
            )
            self._finalize(db, session.id, user_id, cleaned, result, start)
            return result

        # 8. Advice request or general grounded reply (intent-driven bounded context + token budget)
        if emotion.mode == "advice":
            intent = IntentType.ADVICE_REQUEST
            reply = (
                f"{ack_prefix}Let's break it into one small next step. "
                "Tell me the most important outcome you want today, and we can draft a simple plan."
            ).strip()
        elif self.settings.live_llm_enabled or self._provider is not None:
            self.audit.check_spend_budget(
                db,
                user_id=user_id,
                max_daily_spend_usd=self.settings.max_daily_spend_usd,
                estimated_next_cost_usd=self.settings.estimated_cost_per_1k_tokens_usd,
                now_utc=current_utc,
            )
            ctx = self.retriever.retrieve(
                db,
                user_id=user_id,
                intent=IntentType.GENERAL_CHAT,
                query_text=cleaned,
                session_id=session.id,
                now_utc=current_utc,
                run_memo=run_memo,
            )
            msgs = self.retriever.build_llm_messages(ctx, cleaned)
            client = LLMClient(self._get_provider())
            resp = client.complete(
                ProviderRequest(
                    messages=msgs,
                    model=self._resolve_model_name(),
                    timeout_seconds=self.settings.per_call_timeout_seconds,
                    max_output_tokens=self.settings.max_output_tokens,
                )
            )
            est_cost = (
                resp.reported_cost_usd
                if resp.reported_cost_usd is not None
                else ((resp.usage.total_tokens or ctx.estimated_tokens) / 1000.0)
                * self.settings.estimated_cost_per_1k_tokens_usd
            )
            self.audit.record_usage(
                db,
                user_id=user_id,
                provider=resp.provider,
                model=resp.model,
                request_id=resp.request_id,
                usage=resp.usage,
                estimated_cost_usd=est_cost,
            )
            intent = IntentType.GENERAL_CHAT
            reply = resp.text or "How can I help you today?"
        else:
            intent = IntentType.GENERAL_CHAT
            if emotion.language == "km":
                reply = (
                    f"{ack_prefix}សួស្តី! ខ្ញុំជា MITT AI។ "
                    "អ្នកអាចប្រាប់ខ្ញុំឱ្យកត់ត្រាការងារ ឬគ្រាន់តែជជែកគ្នាក៏បាន។"
                ).strip()
            else:
                reply = (
                    f"{ack_prefix}I'm here to help with tasks, reminders, or just talking things through."
                ).strip()

        result = AgentResult(run_id=run_id, intent=intent, reply_text=reply)
        self._finalize(db, session.id, user_id, cleaned, result, start)
        return result

    def _finalize(
        self,
        db: Session,
        session_id: str,
        user_id: str,
        user_text: str,
        result: AgentResult,
        start: float,
    ) -> None:
        self.memory.append_message(
            db, session_id=session_id, user_id=user_id, role="user", content=user_text
        )
        self.memory.append_message(
            db, session_id=session_id, user_id=user_id, role="assistant", content=result.reply_text
        )
        self.audit.record_audit(
            db,
            user_id=user_id,
            action=f"agent.{result.intent.value}",
            outcome="success",
        )
        log_event(
            "agent_turn_complete",
            run_id=result.run_id,
            user_id=user_id,
            intent=result.intent.value,
            outcome="success",
            elapsed_ms=max(0, round((monotonic() - start) * 1000)),
        )
