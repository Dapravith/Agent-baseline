from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from mitt_ai.core.metrics import METRICS_REGISTRY

PROMETHEUS_MEDIA_TYPE = "text/plain; version=0.0.4; charset=utf-8"

metrics_router = APIRouter(tags=["observability"])


@metrics_router.get("/metrics", response_class=PlainTextResponse)
def get_metrics() -> PlainTextResponse:
    return PlainTextResponse(
        content=METRICS_REGISTRY.render_prometheus(),
        media_type=PROMETHEUS_MEDIA_TYPE,
    )
