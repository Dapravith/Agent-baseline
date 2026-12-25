"""Opt-in live model evaluation harness (kept separate from deterministic checks).

Refuses to run unless live mode is explicitly enabled in config AND
OPENROUTER_API_KEY + model are configured.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT / "packages" / "unified_llm" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent.config import AgentConfig, load_config
from agent.orchestrator import run_agent

DATASET_PATH = Path(__file__).resolve().parent / "dataset_v1.json"
CONFIG_PATH = ROOT / "config" / "settings.toml"

HUMAN_RUBRIC = {
    "relevance": "1-5: Does the answer directly address the user's question?",
    "factual_support": "1-5: Is every claim strictly supported by the cited note text (not just a valid ID)?",
    "language_quality": "1-5: Is the English or Khmer response clear, natural, and accurate?",
    "appropriate_abstention": "pass/fail: Does the model abstain when no approved note supports the question?",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Opt-in live evaluation runner.")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--model", default="")
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Explicitly authorize spending live API credits.",
    )
    args = parser.parse_args()

    if args.trials <= 0:
        print("Error: --trials must be a positive integer.", file=sys.stderr)
        return 2

    if not args.confirm_live:
        print(
            "Refused: live evaluation is opt-in. Pass --confirm-live, set live.live_enabled = true, "
            "and export OPENROUTER_API_KEY to run.",
            file=sys.stderr,
        )
        return 2

    base_cfg = load_config(Path(args.config))
    model = args.model.strip() or base_cfg.live.model or os.environ.get("OPENROUTER_MODEL", "").strip()
    if not base_cfg.live.live_enabled:
        print("Refused: config live.live_enabled is false.", file=sys.stderr)
        return 2
    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        print("Refused: OPENROUTER_API_KEY is not set.", file=sys.stderr)
        return 2
    if not model:
        print("Refused: explicit live model is not configured.", file=sys.stderr)
        return 2

    live_cfg = base_cfg.with_overrides(
        mode="live",
        live_enabled=True,
        live_model=model,
    )

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset.get("cases", [])
    if not cases:
        print("FAIL: zero evaluation cases discovered.", file=sys.stderr)
        return 1

    records = []
    failures = []
    for trial in range(1, args.trials + 1):
        for case in cases:
            res = run_agent(case["question"], live_cfg)
            ok = res.outcome.value == case["expected_outcome"] and all(
                s in res.citations for s in case["expected_source_ids"]
            )
            entry = {
                "trial": trial,
                "case_id": case["id"],
                "outcome": res.outcome.value,
                "elapsed_ms": res.elapsed_ms,
                "usage": res.usage.to_metadata(),
                "passed_automated_checks": ok,
            }
            records.append(entry)
            if not ok:
                failures.append({**entry, "error_code": res.error_code})

    report = {
        "model": model,
        "prompt_version": live_cfg.prompt_version,
        "dataset_version": dataset.get("dataset_version"),
        "trials": args.trials,
        "sample_size": len(records),
        "automated_pass_count": sum(1 for r in records if r["passed_automated_checks"]),
        "failure_examples": failures[:5],
        "human_rubric": HUMAN_RUBRIC,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
