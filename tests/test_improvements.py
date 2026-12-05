# tests/test_improvements.py
"""Regressions for the fixes: decomposition, answer extraction, confidence, budget."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import models
from config import FIREWORKS_TASK_TOKEN_CAPS, SKIP_TIER_1
from decomposer import Decomposer
from safe_math import extract_and_evaluate
from tiers import TierTwo, _heuristic_confidence, detect_task_type


class TestImprovements(unittest.TestCase):

    def test_short_numbered_items_still_split(self):
        query = ("1. What is 9 squared? 2. Name three prime numbers. "
                 "3. What year did WWII end?")
        self.assertEqual(len(Decomposer().decompose(query)), 3)

    def test_multiple_and_with_distinct_intents_splits(self):
        query = ("Explain how transformers work and write a Python function that "
                 "implements attention and summarize the result in one sentence")
        subtasks = Decomposer().decompose(query)
        self.assertEqual(len(subtasks), 3)
        self.assertEqual(
            [s.intent for s in subtasks],
            ["knowledge", "generation", "summarization"],
        )

    def test_linear_equation_solved_without_api(self):
        self.assertEqual(extract_and_evaluate("Solve for x: 2x + 5 = 17"), 6)
        self.assertEqual(extract_and_evaluate("3x - 4 = 11"), 5)

    def test_symbolic_math_not_triggered_by_prose(self):
        self.assertIsNone(extract_and_evaluate("I have 2 - 3 apples left"))
        self.assertEqual(extract_and_evaluate("what is 100 / 4 + 7"), 32)

    def test_math_answer_prefers_final_answer_marker(self):
        tier = TierTwo()
        answer = tier._post_process_answer(
            "The answer is 144. Initially there were 240 items.",
            "calculate how many items remain",
            "math",
        )
        self.assertEqual(answer, "144")

    def test_sentiment_negation_is_respected(self):
        tier = TierTwo()
        answer = tier._post_process_answer(
            "The sentiment is not positive, actually negative.",
            "classify the sentiment of this review",
            "sentiment",
        )
        self.assertEqual(answer, "Negative")
        self.assertEqual(_heuristic_confidence(answer, "sentiment"), 0.95)

    def test_confidence_depends_on_intent(self):
        self.assertGreater(
            _heuristic_confidence("Mixed", "sentiment"),
            _heuristic_confidence("Mixed", "general"),
        )
        self.assertEqual(_heuristic_confidence("not sure at all", "math"), 0.5)
        self.assertEqual(_heuristic_confidence("", "general"), 0.0)

    def test_task_detection_and_per_intent_caps(self):
        self.assertEqual(
            detect_task_type("Classify the sentiment of this review", "unknown"),
            "sentiment",
        )
        self.assertEqual(detect_task_type("Extract named entities from: ...", "unknown"), "ner")
        self.assertEqual(
            detect_task_type(
                "This function should return the max of a list but has a bug: "
                "def get_max(nums): return nums[0]. Find and fix it.",
                "generation",
            ),
            "code",
        )
        self.assertEqual(FIREWORKS_TASK_TOKEN_CAPS["sentiment"], 20)
        self.assertEqual(FIREWORKS_TASK_TOKEN_CAPS["code"], 800)

    def test_prewarm_is_safe_when_tier1_disabled(self):
        if SKIP_TIER_1:
            self.assertIsNone(models.prewarm())

    def test_time_budget_short_circuits_remote_call(self):
        tier = TierTwo(api_key="dummy-key")
        result = tier.try_handle(
            "What is the capital of France?", time_budget_remaining=0
        )
        self.assertEqual(result.error, "Time budget exhausted")
        self.assertEqual(tier.call_count, 0)


if __name__ == "__main__":
    unittest.main()
