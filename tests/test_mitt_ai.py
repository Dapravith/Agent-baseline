from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.mitt_ai.draft_task import PHNOM_PENH_TZ, draft_task_from_message


class MittAIDraftTests(unittest.TestCase):
    def test_drafts_task_for_tomorrow_in_phnom_penh_without_invented_fields(self) -> None:
        clock = lambda: datetime(2026, 12, 25, 9, 30, tzinfo=PHNOM_PENH_TZ)
        result = draft_task_from_message(
            "I'm tired. Tomorrow I need to review BPC payment integration.",
            now_fn=clock,
        )
        self.assertIsNotNone(result.proposed_task)
        assert result.proposed_task is not None
        self.assertEqual("Review BPC payment integration", result.proposed_task.title)
        self.assertEqual("2026-12-26", result.proposed_task.due_date)
        self.assertIsNone(result.proposed_task.due_time)
        self.assertIsNone(result.proposed_task.priority)
        self.assertTrue(result.proposed_task.draft_only)
        self.assertTrue(result.requires_confirmation)
        self.assertFalse(result.saved)
        self.assertIn("tired", result.reply_text.lower())
        self.assertIn("save this task", result.reply_text.lower())
        # Draft schema never stores inferred emotions.
        self.assertNotIn("emotion", asdict(result.proposed_task))
        self.assertNotIn("mood", asdict(result.proposed_task))

    def test_just_want_to_talk_proposes_no_task(self) -> None:
        clock = lambda: datetime(2026, 12, 25, 9, 30, tzinfo=PHNOM_PENH_TZ)
        result = draft_task_from_message(
            "I'm tired and just want to talk today.",
            now_fn=clock,
        )
        self.assertIsNone(result.proposed_task)
        self.assertFalse(result.requires_confirmation)
        self.assertFalse(result.saved)
