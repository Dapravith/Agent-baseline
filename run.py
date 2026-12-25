from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys
import unittest

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
PKG_SRC_DIR = ROOT / "packages" / "unified_llm" / "src"

for path in (SRC_DIR, PKG_SRC_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline-first grounded notes agent CLI."
    )
    parser.add_argument("question", nargs="?", default="What is an agent?")
    parser.add_argument(
        "--session",
        default="default",
        help="Session ID for process-local conversation memory.",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "settings.toml"),
        help="Path to TOML configuration file.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Run deterministic test suite.")
    mode.add_argument("--eval", action="store_true", help="Run deterministic evaluation suite.")
    mode.add_argument(
        "--live-eval",
        action="store_true",
        help="Run opt-in live model evaluation (requires explicit live config and API key).",
    )
    args = parser.parse_args()

    if args.test:
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        if suite.countTestCases() == 0:
            print("Error: zero test cases discovered.", file=sys.stderr)
            return 1
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if result.testsRun == 0 or not result.wasSuccessful():
            return 1
        return 0

    if args.eval:
        try:
            runpy.run_path(str(ROOT / "evals" / "run_eval.py"), run_name="__main__")
        except SystemExit as exc:
            return int(exc.code) if isinstance(exc.code, int) else 1
        return 0

    if args.live_eval:
        try:
            runpy.run_path(str(ROOT / "evals" / "run_live_eval.py"), run_name="__main__")
        except SystemExit as exc:
            return int(exc.code) if isinstance(exc.code, int) else 1
        return 0

    from agent.config import load_config
    from agent.orchestrator import run_agent
    from agent.state import Outcome

    try:
        config = load_config(Path(args.config))
    except (OSError, ValueError) as error:
        print(f"Configuration rejected: {error}", file=sys.stderr)
        return 2

    result = run_agent(args.question, config, session_id=args.session)
    if result.outcome == Outcome.INVALID_INPUT:
        print(f"Input rejected: {result.answer}", file=sys.stderr)
        return 2
    if result.outcome in {Outcome.SUCCESS, Outcome.MISSING_EVIDENCE}:
        print(result.answer)
        return 0
    print(result.answer, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
