from __future__ import annotations

import math
import threading
from collections import defaultdict

DEFAULT_LATENCY_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    parts = [f'{key}="{_escape_label_value(val)}"' for key, val in sorted(labels.items())]
    return "{" + ",".join(parts) + "}"


def _format_float(value: float) -> str:
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if math.isnan(value):
        return "NaN"
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


class MetricsRegistry:
    """Thread-safe in-process Prometheus exposition metrics registry."""

    def __init__(self, latency_buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS) -> None:
        self._lock = threading.Lock()
        self._buckets = tuple(sorted(latency_buckets))
        self._request_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._latency_bucket_counts: dict[str, list[int]] = {}
        self._latency_sums: dict[str, float] = defaultdict(float)
        self._latency_counts: dict[str, int] = defaultdict(int)
        self._cache_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._reminder_counts: dict[str, int] = defaultdict(int)
        self._llm_spend_usd: dict[str, float] = defaultdict(float)
        self._llm_spend_budget_usd: float = 0.0
        self._db_ready: int = 1

    def record_request(self, route: str, status_code: int, duration_seconds: float) -> None:
        duration = max(0.0, float(duration_seconds))
        status_str = str(status_code)
        with self._lock:
            self._request_counts[(route, status_str)] += 1
            buckets = self._latency_bucket_counts.get(route)
            if buckets is None:
                buckets = [0] * (len(self._buckets) + 1)
                self._latency_bucket_counts[route] = buckets
            for idx, upper_bound in enumerate(self._buckets):
                if duration <= upper_bound:
                    buckets[idx] += 1
            buckets[-1] += 1
            self._latency_sums[route] += duration
            self._latency_counts[route] += 1

    def record_cache_hit(self, cache_name: str = "profile") -> None:
        with self._lock:
            self._cache_counts[(cache_name, "hit")] += 1

    def record_cache_miss(self, cache_name: str = "profile") -> None:
        with self._lock:
            self._cache_counts[(cache_name, "miss")] += 1

    def record_reminder_dispatch(self, outcome: str, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self._reminder_counts[outcome] += count

    def record_llm_spend(self, amount_usd: float, provider: str = "default") -> None:
        if amount_usd < 0:
            return
        with self._lock:
            self._llm_spend_usd[provider] += float(amount_usd)

    def set_llm_spend_budget(self, budget_usd: float) -> None:
        with self._lock:
            self._llm_spend_budget_usd = max(0.0, float(budget_usd))

    def set_db_ready(self, is_ready: bool) -> None:
        with self._lock:
            self._db_ready = 1 if is_ready else 0

    def reset(self) -> None:
        with self._lock:
            self._request_counts.clear()
            self._latency_bucket_counts.clear()
            self._latency_sums.clear()
            self._latency_counts.clear()
            self._cache_counts.clear()
            self._reminder_counts.clear()
            self._llm_spend_usd.clear()
            self._llm_spend_budget_usd = 0.0
            self._db_ready = 1

    def render_prometheus(self) -> str:
        with self._lock:
            request_counts = dict(self._request_counts)
            latency_buckets = {route: list(counts) for route, counts in self._latency_bucket_counts.items()}
            latency_sums = dict(self._latency_sums)
            latency_counts = dict(self._latency_counts)
            cache_counts = dict(self._cache_counts)
            reminder_counts = dict(self._reminder_counts)
            llm_spend = dict(self._llm_spend_usd)
            llm_budget = self._llm_spend_budget_usd
            db_ready = self._db_ready

        lines: list[str] = []

        lines.append("# HELP mitt_http_requests_total Total HTTP requests handled by route and status.")
        lines.append("# TYPE mitt_http_requests_total counter")
        for (route, status), count in sorted(request_counts.items()):
            labels = _format_labels({"route": route, "status": status})
            lines.append(f"mitt_http_requests_total{labels} {count}")

        lines.append("# HELP mitt_http_request_duration_seconds HTTP request latency histogram in seconds.")
        lines.append("# TYPE mitt_http_request_duration_seconds histogram")
        for route in sorted(latency_buckets):
            counts = latency_buckets[route]
            for idx, upper_bound in enumerate(self._buckets):
                labels = _format_labels({"le": _format_float(upper_bound), "route": route})
                lines.append(f"mitt_http_request_duration_seconds_bucket{labels} {counts[idx]}")
            inf_labels = _format_labels({"le": "+Inf", "route": route})
            lines.append(f"mitt_http_request_duration_seconds_bucket{inf_labels} {counts[-1]}")
            route_labels = _format_labels({"route": route})
            lines.append(
                f"mitt_http_request_duration_seconds_sum{route_labels} {_format_float(latency_sums[route])}"
            )
            lines.append(f"mitt_http_request_duration_seconds_count{route_labels} {latency_counts[route]}")

        lines.append("# HELP mitt_cache_operations_total Total cache lookups by cache name and outcome.")
        lines.append("# TYPE mitt_cache_operations_total counter")
        for (cache_name, outcome), count in sorted(cache_counts.items()):
            labels = _format_labels({"cache": cache_name, "outcome": outcome})
            lines.append(f"mitt_cache_operations_total{labels} {count}")

        lines.append("# HELP mitt_reminder_dispatches_total Total reminder dispatch attempts by outcome.")
        lines.append("# TYPE mitt_reminder_dispatches_total counter")
        for outcome, count in sorted(reminder_counts.items()):
            labels = _format_labels({"outcome": outcome})
            lines.append(f"mitt_reminder_dispatches_total{labels} {count}")

        lines.append("# HELP mitt_llm_spend_usd_total Cumulative LLM spend in USD by provider.")
        lines.append("# TYPE mitt_llm_spend_usd_total counter")
        for provider, amount in sorted(llm_spend.items()):
            labels = _format_labels({"provider": provider})
            lines.append(f"mitt_llm_spend_usd_total{labels} {_format_float(amount)}")

        lines.append("# HELP mitt_llm_spend_budget_usd Configured LLM spend budget ceiling in USD.")
        lines.append("# TYPE mitt_llm_spend_budget_usd gauge")
        lines.append(f"mitt_llm_spend_budget_usd {_format_float(llm_budget)}")

        lines.append("# HELP mitt_db_ready Database readiness probe status (1=ready, 0=unavailable).")
        lines.append("# TYPE mitt_db_ready gauge")
        lines.append(f"mitt_db_ready {db_ready}")

        return "\n".join(lines) + "\n"


METRICS_REGISTRY = MetricsRegistry()
