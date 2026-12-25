from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session
from unified_llm import Message

from mitt_ai.agent.prompts import SYSTEM_PROMPT
from mitt_ai.agent.state import IntentType
from mitt_ai.core.cache import ProfileSnapshot
from mitt_ai.core.config import Settings
from mitt_ai.db.models import utcnow
from mitt_ai.services.memory_service import MemoryService, MessageProjection, RankedMemory
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.reminder_service import ReminderProjection, ReminderService
from mitt_ai.services.task_service import TaskService, TaskSummary


@dataclass(frozen=True)
class RetrievalPlan:
    intent: IntentType
    fetch_profile: bool = True
    fetch_recent_messages: bool = False
    fetch_summary: bool = False
    fetch_memories: bool = False
    fetch_active_tasks: bool = False
    fetch_today_tasks: bool = False
    fetch_overdue_tasks: bool = False
    fetch_projects: bool = False
    fetch_reminders: bool = False


@dataclass(frozen=True)
class RetrievedContext:
    intent: IntentType
    profile: ProfileSnapshot
    recent_messages: tuple[MessageProjection, ...] = ()
    conversation_summary: str | None = None
    memories: tuple[RankedMemory, ...] = ()
    active_tasks: tuple[TaskSummary, ...] = ()
    today_tasks: tuple[TaskSummary, ...] = ()
    overdue_tasks: tuple[TaskSummary, ...] = ()
    projects: tuple[str, ...] = ()
    reminders: tuple[ReminderProjection, ...] = ()
    estimated_tokens: int = 0
    slices_fetched: tuple[str, ...] = field(default_factory=tuple)


def plan_for_intent(intent: IntentType) -> RetrievalPlan:
    """Select only the minimal database slices required for the classified intent."""
    if intent == IntentType.GENERAL_CHAT:
        return RetrievalPlan(
            intent=intent,
            fetch_profile=True,
            fetch_recent_messages=True,
            fetch_summary=True,
        )
    if intent in {IntentType.EMOTIONAL_LISTENING, IntentType.ADVICE_REQUEST}:
        return RetrievalPlan(
            intent=intent,
            fetch_profile=True,
            fetch_recent_messages=True,
            fetch_memories=True,
        )
    if intent == IntentType.CREATE_TASK:
        return RetrievalPlan(
            intent=intent,
            fetch_profile=True,
            fetch_active_tasks=True,
            fetch_projects=True,
        )
    if intent == IntentType.LIST_TASKS:
        return RetrievalPlan(
            intent=intent,
            fetch_profile=True,
            fetch_active_tasks=True,
        )
    if intent == IntentType.DAILY_PLANNING:
        return RetrievalPlan(
            intent=intent,
            fetch_profile=True,
            fetch_today_tasks=True,
            fetch_overdue_tasks=True,
            fetch_reminders=True,
        )
    if intent == IntentType.CREATE_REMINDER:
        return RetrievalPlan(
            intent=intent,
            fetch_profile=True,
            fetch_reminders=True,
        )
    if intent == IntentType.LIST_MEMORY:
        return RetrievalPlan(
            intent=intent,
            fetch_profile=True,
            fetch_memories=True,
        )
    if intent == IntentType.PROFILE_UPDATE:
        return RetrievalPlan(intent=intent, fetch_profile=True)
    return RetrievalPlan(intent=intent, fetch_profile=True)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ContextRetriever:
    """Intent-driven, bounded, token-budgeted context retriever with per-run memoization.

    Never executes arbitrary LLM-generated SQL; only calls approved parameterized
    repository methods scoped to the authenticated ``user_id``.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        profiles: ProfileService,
        memory: MemoryService,
        tasks: TaskService,
        reminders: ReminderService,
    ) -> None:
        self.settings = settings
        self.profiles = profiles
        self.memory = memory
        self.tasks = tasks
        self.reminders = reminders

    def retrieve(
        self,
        db: Session,
        *,
        user_id: str,
        intent: IntentType,
        query_text: str,
        session_id: str | None = None,
        project: str | None = None,
        now_utc: datetime | None = None,
        run_memo: dict[str, object] | None = None,
    ) -> RetrievedContext:
        plan = plan_for_intent(intent)
        memo = run_memo if run_memo is not None else {}
        current_utc = (now_utc or utcnow()).astimezone(UTC)
        slices: list[str] = []

        if "profile" in memo:
            profile = memo["profile"]
            assert isinstance(profile, ProfileSnapshot)
        else:
            profile = self.profiles.get_profile_snapshot(db, user_id)
            memo["profile"] = profile
            slices.append("profile")

        tz = ZoneInfo(profile.timezone)
        local_today = current_utc.astimezone(tz).date().isoformat()

        recent_messages: list[MessageProjection] = []
        if plan.fetch_recent_messages and session_id:
            recent_messages = self.memory.get_recent_messages_projected(
                db,
                session_id=session_id,
                user_id=user_id,
                limit=self.settings.retrieval_max_messages,
                now_utc=current_utc,
            )
            slices.append("recent_messages")

        summary: str | None = None
        if plan.fetch_summary and session_id and self.settings.retrieval_max_summaries > 0:
            summary = self.memory.get_latest_summary(db, session_id=session_id, user_id=user_id)
            slices.append("summary")

        memories: list[RankedMemory] = []
        if plan.fetch_memories:
            memories = self.memory.retrieve_relevant_memories(
                db,
                user_id=user_id,
                query_text=query_text,
                memory_consent=profile.memory_consent,
                project=project,
                limit=self.settings.retrieval_max_memories,
                now_utc=current_utc,
            )
            slices.append("memories")

        active_tasks: list[TaskSummary] = []
        if plan.fetch_active_tasks:
            active_tasks = self.tasks.list_tasks_projected(
                db,
                user_id=user_id,
                status="pending",
                project=project,
                limit=self.settings.retrieval_max_tasks,
            )
            slices.append("active_tasks")

        today_tasks: list[TaskSummary] = []
        if plan.fetch_today_tasks:
            today_tasks = self.tasks.list_tasks_projected(
                db,
                user_id=user_id,
                status="pending",
                due_date=local_today,
                limit=self.settings.retrieval_max_tasks,
            )
            slices.append("today_tasks")

        overdue_tasks: list[TaskSummary] = []
        if plan.fetch_overdue_tasks:
            overdue_tasks = self.tasks.list_tasks_projected(
                db,
                user_id=user_id,
                status="pending",
                overdue_before=local_today,
                limit=self.settings.retrieval_max_tasks,
            )
            slices.append("overdue_tasks")

        projects: list[str] = []
        if plan.fetch_projects:
            projects = self.tasks.list_active_projects(
                db, user_id=user_id, limit=self.settings.retrieval_max_tasks
            )
            slices.append("projects")

        reminders: list[ReminderProjection] = []
        if plan.fetch_reminders:
            reminders = self.reminders.list_upcoming_projected(
                db, user_id=user_id, limit=self.settings.retrieval_max_reminders
            )
            slices.append("reminders")

        ctx = RetrievedContext(
            intent=intent,
            profile=profile,
            recent_messages=tuple(recent_messages),
            conversation_summary=summary,
            memories=tuple(memories),
            active_tasks=tuple(active_tasks),
            today_tasks=tuple(today_tasks),
            overdue_tasks=tuple(overdue_tasks),
            projects=tuple(projects),
            reminders=tuple(reminders),
            slices_fetched=tuple(slices),
        )
        return self._apply_token_budget(ctx, query_text)

    def _apply_token_budget(self, ctx: RetrievedContext, query_text: str) -> RetrievedContext:
        budget = self.settings.context_token_budget
        used = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(query_text) + 40

        kept_memories: list[RankedMemory] = []
        for m in ctx.memories:
            cost = estimate_tokens(m.content) + 8
            if used + cost <= budget:
                kept_memories.append(m)
                used += cost

        kept_messages_rev: list[MessageProjection] = []
        for msg in reversed(ctx.recent_messages):
            cost = estimate_tokens(msg.content) + 6
            if used + cost <= budget:
                kept_messages_rev.append(msg)
                used += cost
        kept_messages = list(reversed(kept_messages_rev))

        summary = ctx.conversation_summary
        if summary and used + estimate_tokens(summary) > budget:
            summary = None
        elif summary:
            used += estimate_tokens(summary)

        return RetrievedContext(
            intent=ctx.intent,
            profile=ctx.profile,
            recent_messages=tuple(kept_messages),
            conversation_summary=summary,
            memories=tuple(kept_memories),
            active_tasks=ctx.active_tasks,
            today_tasks=ctx.today_tasks,
            overdue_tasks=ctx.overdue_tasks,
            projects=ctx.projects,
            reminders=ctx.reminders,
            estimated_tokens=used,
            slices_fetched=ctx.slices_fetched,
        )

    def build_llm_messages(self, ctx: RetrievedContext, user_text: str) -> tuple[Message, ...]:
        """Build chronological LLM messages with exactly one system instruction."""
        context_lines = [
            SYSTEM_PROMPT,
            f"User timezone: {ctx.profile.timezone}. Preferred language: {ctx.profile.preferred_language}.",
        ]
        if ctx.conversation_summary:
            context_lines.append(f"Earlier summary: {ctx.conversation_summary}")
        if ctx.memories:
            mem_text = "; ".join(f"[{m.category}] {m.content}" for m in ctx.memories)
            context_lines.append(f"Authorized memories: {mem_text}")
        if ctx.today_tasks:
            t_text = "; ".join(t.title for t in ctx.today_tasks)
            context_lines.append(f"Today's tasks: {t_text}")
        if ctx.overdue_tasks:
            o_text = "; ".join(f"{t.title} (due {t.due_date})" for t in ctx.overdue_tasks)
            context_lines.append(f"Overdue tasks: {o_text}")
        if ctx.reminders:
            r_text = "; ".join(r.title for r in ctx.reminders)
            context_lines.append(f"Upcoming reminders: {r_text}")

        messages: list[Message] = [Message(role="system", content="\n".join(context_lines))]
        for msg in ctx.recent_messages:
            role = "assistant" if msg.role == "assistant" else "user"
            messages.append(Message(role=role, content=msg.content))
        messages.append(Message(role="user", content=user_text))
        return tuple(messages)
