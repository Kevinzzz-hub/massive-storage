"""Regression tests for the competition score scale and coefficients."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "rag-anything-experiments"
    / "rag_scripts"
    / "calculate_final_score.py"
)
SPEC = importlib.util.spec_from_file_location("calculate_final_score", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
score_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score_module)


class FinalScoreTests(unittest.TestCase):
    def test_accuracy_is_scaled_to_100_points(self) -> None:
        score = score_module.calculate_final_score(
            accuracy=0.9,
            actual_build_time=100,
            actual_search_time=100,
            baseline_build_time=100,
            baseline_search_time=100,
            coefficient_a=1.0,
            coefficient_b=5.0,
        )
        self.assertAlmostEqual(score, 90.0)

    def test_time_penalties_use_documented_weights(self) -> None:
        score = score_module.calculate_final_score(
            accuracy=0.9,
            actual_build_time=120,
            actual_search_time=110,
            baseline_build_time=100,
            baseline_search_time=100,
            coefficient_a=1.0,
            coefficient_b=5.0,
        )
        self.assertAlmostEqual(score, 88.9)

    def test_default_beta_matches_competition_document(self) -> None:
        self.assertEqual(score_module.DEFAULT_COEFFICIENT_B, 5.0)

    def test_time_penalties_are_capped_at_one_relative_unit(self) -> None:
        score = score_module.calculate_final_score(
            accuracy=1.0,
            actual_build_time=400,
            actual_search_time=300,
            baseline_build_time=100,
            baseline_search_time=100,
            coefficient_a=1.0,
            coefficient_b=5.0,
        )
        self.assertAlmostEqual(score, 94.0)

    def test_faster_than_baseline_keeps_official_negative_penalty_bonus(self) -> None:
        score = score_module.calculate_final_score(
            accuracy=0.9,
            actual_build_time=50,
            actual_search_time=50,
            baseline_build_time=100,
            baseline_search_time=100,
            coefficient_a=1.0,
            coefficient_b=5.0,
        )
        self.assertAlmostEqual(score, 93.0)


if __name__ == "__main__":
    unittest.main()
