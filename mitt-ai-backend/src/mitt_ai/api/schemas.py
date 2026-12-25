from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    session_id: str | None = None


class ChatButton(BaseModel):
    label: str
    callback_data: str


class ChatResponse(BaseModel):
    run_id: str
    intent: str
    reply_text: str
    requires_confirmation: bool = False
    confirmation_id: str | None = None
    buttons: list[ChatButton] = Field(default_factory=list)


class ProfileUpdateRequest(BaseModel):
    display_name: str | None = None
    preferred_language: str | None = None
    timezone: str | None = None
    quiet_hours_start: str | None = None
    quiet_hours_end: str | None = None
    memory_consent: bool | None = None


class ProfileResponse(BaseModel):
    user_id: str
    display_name: str
    preferred_language: str
    timezone: str
    quiet_hours_start: str
    quiet_hours_end: str
    memory_consent: bool


class TaskCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    due_date: str | None = None
    due_time: str | None = None
    priority: str | None = None
    project: str | None = None
    idempotency_key: str | None = None


class TaskUpdateRequest(BaseModel):
    expected_version: int | None = None
    title: str | None = None
    due_date: str | None = None
    due_time: str | None = None
    priority: str | None = None
    project: str | None = None


class TaskResponse(BaseModel):
    id: str
    title: str
    due_date: str | None
    due_time: str | None
    priority: str | None
    project: str | None
    status: str
    version: int


class ConfirmRequest(BaseModel):
    idempotency_key: str = Field(min_length=1, max_length=128)


class ReminderCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    remind_at: datetime
    recurrence: str = "none"
    task_id: str | None = None


class ReminderResponse(BaseModel):
    id: str
    title: str
    remind_at_utc: datetime
    timezone: str
    recurrence: str
    status: str


class MemoryCreateRequest(BaseModel):
    category: str
    key: str
    content: str = Field(min_length=1, max_length=500)


class MemoryResponse(BaseModel):
    id: str
    category: str
    key: str
    content: str
