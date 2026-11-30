from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluate_models import (
    confused_pairs, coverage_analysis, evaluate_metrics, held_out_evaluation, operating_point,
    threshold_curve, validate_freeze,
)
from train_models import digest, json_write


class FinalEvaluationTest(unittest.TestCase):
    def test_metrics_use_all_classes_and_correct_weighting(self):
        labels = np.array([0, 0, 0, 1])
        top = np.array([[0, 1, 2], [1, 0, 2], [1, 2, 0], [1, 0, 2]])
        metrics, counts, per_class = evaluate_metrics(labels, top)
        self.assertEqual(metrics["top1_accuracy"], 0.5)
        self.assertEqual(metrics["top3_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 40)
        self.assertEqual(metrics["weighted_f1"], 0.5)
        np.testing.assert_array_equal(counts[:2, :2], [[1, 2], [0, 1]])
        np.testing.assert_allclose(per_class[0], [1, 1 / 3, 0.5, 3])
        pairs = confused_pairs(counts, [f"G{i}" for i in range(40)])
        self.assertEqual(pairs[0], {"gloss_a": "G0", "gloss_b": "G1", "a_to_b": 2, "b_to_a": 0, "total": 2})

    def test_threshold_uses_minimum_retention_and_protects_zero_accepted(self):
        probs = np.array([0.95, 0.8, 0.6, 0.4, 0.2])
        correct = np.array([True, True, True, True, False])
        curve = threshold_curve(probs, correct)
        self.assertEqual(curve[0]["accepted_accuracy"], 0.8)
        self.assertIsNone(curve[-1]["accepted_accuracy"])
        operating = operating_point(curve)
        self.assertEqual(operating["threshold"], 0.3)
        self.assertEqual(operating["accepted"], 4)
        self.assertEqual(operating["accepted_accuracy"], 1.0)

    def test_coverage_analysis_keeps_clips_including_full_coverage(self):
        coverage = np.array([0.1, 0.2, 0.4, 1.0])
        correct = np.array([False, False, True, True])
        bins, correlation = coverage_analysis(coverage, correct)
        self.assertLess(correlation, 0)
        self.assertEqual([r["clips"] for r in bins], [2, 1, 0, 1])
        self.assertEqual(sum(r["errors"] for r in bins), 2)
        self.assertIsNone(bins[2]["accuracy"])

    def test_unfrozen_evaluation_never_loads_test_arrays(self):
        with tempfile.TemporaryDirectory() as directory, patch("evaluate_models.test_dataset") as test_data:
            with self.assertRaisesRegex(ValueError, "before opening"):
                held_out_evaluation(Path(directory))
            test_data.assert_not_called()

    def test_frozen_files_and_threshold_are_integrity_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            final = Path(directory)
            files = (
                "model.pt", "validation_selection.json", "class_mapping.json", "preprocessing_config.json",
                "architecture.json", "training_config.json", "validation_report.json",
            )
            for filename in files:
                (final / filename).write_text("{}")
            point = {"threshold": 0.5}
            json_write(final / "validation_report.json", {"selected_operating_point": point})
            locked = {
                "status": "frozen_on_validation", "operating_point": point,
                "sha256": {filename: digest(final / filename) for filename in files},
            }
            json_write(final / "freeze.json", locked)
            self.assertEqual(validate_freeze(final), locked)
            json_write(final / "freeze.json", {**locked, "operating_point": {"threshold": 0.7}})
            with self.assertRaisesRegex(ValueError, "threshold changed"):
                validate_freeze(final)
            (final / "model.pt").write_text("modified")
            with self.assertRaisesRegex(ValueError, "model files changed"):
                validate_freeze(final)


if __name__ == "__main__":
    unittest.main()
