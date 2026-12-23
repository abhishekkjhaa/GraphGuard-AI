"""Synthetic unit tests for the AMLSim v2 CPU baseline boundary and utilities."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.graph.train_amlsim_v2_cpu import (
    candidate_specs,
    load_train_validation_labels,
    make_pipeline,
    select_f1_threshold,
    threshold_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_DIR = PROJECT_ROOT / "data" / "processed" / "amlsim" / "benchmark_v2"


class AmlsimV2CpuTests(unittest.TestCase):
    def test_candidate_models_use_only_two_cpu_baseline_families(self) -> None:
        specs = candidate_specs(2027)
        self.assertEqual({spec["family"] for spec in specs}, {"logistic_regression", "random_forest"})
        self.assertEqual(len(specs), 14)
        self.assertTrue(all(spec["random_state"] == 2027 for spec in specs))
        self.assertTrue(all(spec["n_jobs"] == -1 for spec in specs if spec["family"] == "random_forest"))

    def test_schema_is_exactly_19_primary_features(self) -> None:
        schema = json.loads((V2_DIR / "feature_schema_v2.json").read_text(encoding="utf-8"))
        columns = schema["primary_feature_columns"]
        experimental = set(schema["experimental_proxy_sensitivity_columns"])
        self.assertEqual(len(columns), 19)
        self.assertEqual(len(set(columns)), 19)
        self.assertFalse(set(columns) & experimental)
        self.assertNotIn("fraudStep", columns)
        self.assertNotIn("isFraud", columns)

    def test_unselected_test_label_cell_is_not_parsed(self) -> None:
        # The deliberately malformed excluded label proves the loader skips its value.
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "labels.csv"
            path.write_text("nodeid,isFraud\ntrain-a,1\nvalid-a,0\ntest-a,NEVER_PARSE_ME\n", encoding="utf-8")
            train, validation = load_train_validation_labels(path, ["train-a"], ["valid-a"])
        self.assertEqual(train, {"train-a": 1})
        self.assertEqual(validation, {"valid-a": 0})

    def test_logistic_preprocessing_is_fit_only_on_training_rows(self) -> None:
        config = next(spec for spec in candidate_specs() if spec["family"] == "logistic_regression")
        pipeline = make_pipeline(config)
        x_train = np.asarray([[0.0, 10.0], [2.0, 14.0], [4.0, 18.0], [6.0, 22.0]])
        y_train = np.asarray([0, 0, 1, 1])
        x_validation = np.asarray([[1_000_000.0, -1_000_000.0]])
        pipeline.fit(x_train, y_train)
        np.testing.assert_allclose(pipeline.named_steps["imputer"].statistics_, np.median(x_train, axis=0))
        np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, np.mean(x_train, axis=0))
        self.assertFalse(np.allclose(pipeline.named_steps["scaler"].mean_, np.mean(np.vstack([x_train, x_validation]), axis=0)))

    def test_random_forest_imputer_is_fit_only_on_training_rows(self) -> None:
        config = next(spec for spec in candidate_specs() if spec["family"] == "random_forest")
        pipeline = make_pipeline(config)
        x_train = np.asarray([[0.0, 10.0], [2.0, 14.0], [4.0, 18.0], [6.0, 22.0]])
        y_train = np.asarray([0, 0, 1, 1])
        pipeline.fit(x_train, y_train)
        np.testing.assert_allclose(pipeline.named_steps["imputer"].statistics_, np.median(x_train, axis=0))
        self.assertNotIn("scaler", pipeline.named_steps)

    def test_threshold_selection_and_confusion_matrix_are_validation_metrics(self) -> None:
        labels = np.asarray([0, 0, 0, 1, 1, 1])
        scores = np.asarray([0.05, 0.15, 0.45, 0.50, 0.80, 0.95])
        threshold = select_f1_threshold(labels, scores)
        metrics = threshold_metrics(labels, scores, threshold)
        self.assertGreaterEqual(threshold, 0.0)
        self.assertLessEqual(threshold, 1.0)
        self.assertEqual(sum(metrics["confusion_matrix"]["matrix"][0]), 3)
        self.assertEqual(sum(metrics["confusion_matrix"]["matrix"][1]), 3)
        self.assertGreaterEqual(metrics["false_positive_rate"], 0.0)
        self.assertLessEqual(metrics["false_positive_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
