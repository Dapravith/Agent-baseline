"""Second standalone consumer of unified_llm outside the agent directory.

Demonstrates reusing the typed provider contract for a small news headline
reviewer without importing anything from ``src/agent``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

try:
    from unified_llm import (
        LLMClient,
        Message,
        Provider,
        ProviderCapabilities,
        ProviderRequest,
        ProviderResponse,
        Usage,
    )
except ModuleNotFoundError:
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "packages" / "unified_llm" / "src"))
    from unified_llm import (
        LLMClient,
        Message,
        Provider,
        ProviderCapabilities,
        ProviderRequest,
        ProviderResponse,
        Usage,
    )


@dataclass(frozen=True)
class NewsReview:
    headline: str
    summary: str
    provider: str
    model: str
    usage_status: str


class OfflineNewsReviewerDouble:
    """Deterministic test double for offline news review demos."""

    provider_name = "offline-news-double"
    capabilities = ProviderCapabilities(
        supports_tools=False,
        supports_parallel_tool_calls=False,
        supports_json_mode=False,
    )

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        user_text = request.messages[-1].content or ""
        return ProviderResponse(
            provider=self.provider_name,
            model=request.model,
            finish_reason="stop",
            request_id="news-offline-1",
            usage=Usage.unknown(),
            text=f"Needs verification before publishing: {user_text.strip()}",
        )


def review_headline(
    headline: str,
    *,
    provider: Provider | None = None,
    model: str = "offline-news-double-v1",
) -> NewsReview:
    if not isinstance(headline, str) or not headline.strip():
        raise ValueError("Headline must not be empty.")
    client = LLMClient(provider or OfflineNewsReviewerDouble())
    response = client.complete(
        ProviderRequest(
            model=model,
            messages=(
                Message(
                    role="system",
                    content="Review the headline for clarity and flag claims needing verification.",
                ),
                Message(role="user", content=headline.strip()),
            ),
            max_output_tokens=128,
        )
    )
    return NewsReview(
        headline=headline.strip(),
        summary=response.text or "",
        provider=response.provider,
        model=response.model,
        usage_status=response.usage.to_metadata()["status"],
    )


if __name__ == "__main__":
    sample = " ".join(sys.argv[1:]) or "Local bank announces new payment gateway rollout."
    result = review_headline(sample)
    print(f"[{result.provider}/{result.model}] {result.summary}")
