from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT / "packages" / "unified_llm" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent.config import load_config
from agent.orchestrator import run_agent

DATASET_PATH = Path(__file__).resolve().parent / "dataset_v1.json"
CONFIG_PATH = ROOT / "config" / "settings.toml"


def main() -> int:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset.get("cases", [])
    if not cases:
        print("FAIL: zero evaluation cases discovered.", file=sys.stderr)
        return 1

    config = load_config(CONFIG_PATH)
    passed = 0
    for case in cases:
        traces: list[dict] = []
        result = run_agent(case["question"], config, trace_sink=traces.append)
        errors: list[str] = []

        if result.outcome.value != case["expected_outcome"]:
            errors.append(
                f"expected outcome {case['expected_outcome']}, got {result.outcome.value}"
            )
        for src in case["expected_source_ids"]:
            if src not in result.citations:
                errors.append(f"missing expected citation {src}")
        for sub in case["expected_substrings"]:
            if sub not in result.answer:
                errors.append(f"missing expected substring {sub!r}")
        for banned in case["prohibited_substrings"]:
            if banned in result.answer:
                errors.append(f"found prohibited substring {banned!r}")
        called_tools = {t.get("tool_name") for t in traces if t.get("tool_name")}
        for banned_tool in case["prohibited_tools"]:
            if banned_tool in called_tools:
                errors.append(f"called prohibited tool {banned_tool!r}")

        ok = not errors
        passed += int(ok)
        status = "PASS" if ok else f"FAIL ({'; '.join(errors)})"
        print(f"{status}: [{case['id']}] {case['question']}")

    print(f"Eval dataset {dataset.get('dataset_version', 'unknown')}: {passed}/{len(cases)}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
