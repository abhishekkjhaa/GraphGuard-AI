from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.graph.run_amlsim_epoch_budget_sensitivity import (
    EXPERIMENT_NAME,
    MAX_EPOCHS,
    PATIENCE,
    SEED,
    run_epoch_budget_sensitivity,
)


class EpochBudgetSensitivityTests(unittest.TestCase):
    def _make_safe_fixture(self, root: Path) -> tuple[Path, list[str]]:
        data = root / "safe_bundle"
        data.mkdir()
        feature_names = [
            "init_balance", "in_tx_count", "out_tx_count", "total_tx_count",
            "in_unique_counterparties", "out_unique_counterparties", "unique_counterparties",
            "in_value_sum", "out_value_sum", "in_value_mean", "out_value_mean", "net_inflow",
            "in_active_step_count", "out_active_step_count", "active_step_count",
            "first_seen_step", "last_seen_step", "reciprocal_counterparties", "self_loop_count",
        ]
        (data / "feature_schema_v2.json").write_text(json.dumps({
            "primary_feature_columns": feature_names,
            "experimental_proxy_sensitivity_columns": [
                "repeated_in_pair_rows", "repeated_out_pair_rows",
                "exact_duplicate_in_rows", "exact_duplicate_out_rows",
            ],
        }), encoding="utf-8")
        train_ids = [f"n{index}" for index in range(12)]
        validation_ids = [f"n{index}" for index in range(12, 16)]
        all_ids = train_ids + validation_ids
        with (data / "primary_account_features_v2.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["nodeid", *feature_names])
            for index, node_id in enumerate(all_ids):
                writer.writerow([node_id, *[float((index + 1) * (feature_index + 1) % 17) for feature_index in range(19)]])
        (data / "split_manifest_kaggle.json").write_text(json.dumps({
            "manifest_version": 2,
            "split_name": "v2_stratified_random_node_split",
            "seed": SEED,
            "assignments_sha256": "cpu-fixture-split-sha256",
            "node_ids_by_split": {"train": train_ids, "validation": validation_ids},
        }), encoding="utf-8")
        with (data / "transactions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sourceNodeId", "targetNodeId", "value", "time"])
            for index in range(len(all_ids)):
                writer.writerow([all_ids[index], all_ids[(index + 1) % len(all_ids)], 10 + index, index % 5])
                writer.writerow([all_ids[(index + 2) % len(all_ids)], all_ids[index], 3 + index, index % 5])
        with (data / "train_validation_labels.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["nodeid", "isFraud"])
            for index, node_id in enumerate(train_ids):
                writer.writerow([node_id, index % 2])
            for label, node_id in zip([0, 1, 0, 1], validation_ids):
                writer.writerow([node_id, label])
        return data, validation_ids

    def test_60_epoch_run_is_separate_and_preserves_split_and_label_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, validation_ids = self._make_safe_fixture(root)
            output = root / "epoch_budget_sensitivity_60"
            result = run_epoch_budget_sensitivity(data_root=data, output_dir=output, device_name="cpu")

            comparison = result["comparison"]
            summary = result["epoch_budget_sensitivity"]
            self.assertEqual(comparison["experiment"], EXPERIMENT_NAME)
            self.assertEqual(comparison["shared_settings"]["seed"], 2027)
            self.assertEqual(comparison["shared_settings"]["epochs_max"], MAX_EPOCHS)
            self.assertEqual(comparison["shared_settings"]["epoch_budget_limit"], MAX_EPOCHS)
            self.assertEqual(comparison["shared_settings"]["patience"], PATIENCE)
            self.assertEqual(comparison["shared_settings"]["split_assignments_sha256"], "cpu-fixture-split-sha256")
            self.assertFalse(comparison["shared_settings"]["test_split_membership_accessed"])
            self.assertFalse(comparison["shared_settings"]["test_labels_parsed"])
            self.assertFalse(summary["test_split_membership_accessed"])
            self.assertFalse(summary["test_labels_parsed"])
            self.assertEqual(set(json.loads((data / "split_manifest_kaggle.json").read_text())["node_ids_by_split"]),
                             {"train", "validation"})

            for model in ("self_only_mlp", "graphsage"):
                config = json.loads((output / model / "run_config.json").read_text())
                metrics = json.loads((output / model / "validation_metrics.json").read_text())
                self.assertEqual(config["seed"], SEED)
                self.assertEqual(config["epochs"], 60)
                self.assertEqual(config["patience"], PATIENCE)
                self.assertEqual(config["feature_count"], 19)
                self.assertEqual(config["dropout"], 0.1)
                self.assertEqual(config["learning_rate"], 1e-3)
                self.assertEqual(config["weight_decay"], 1e-4)
                self.assertEqual(config["class_weight"], "balanced")
                self.assertFalse(config.get("test_labels_parsed", False))
                expected_architecture = (
                    "two-hidden-layer self-only MLP; no graph message passing"
                    if model == "self_only_mlp" else "two-layer directional mean GraphSAGE"
                )
                expected_hidden = 48 if model == "self_only_mlp" else 16
                self.assertEqual(config["architecture"], expected_architecture)
                self.assertEqual(config["hidden_channels"], expected_hidden)
                with (output / model / "training_log.jsonl").open(encoding="utf-8") as stream:
                    curve = [json.loads(line) for line in stream]
                self.assertTrue(1 <= len(curve) <= MAX_EPOCHS)
                self.assertTrue(all({"train_loss", "validation_pr_auc", "validation_roc_auc"} <= row.keys()
                                    for row in curve))
                model_summary = summary["models"][model]
                self.assertEqual(model_summary["best_validation_pr_auc_epoch_first"],
                                 max(curve, key=lambda row: row["validation_pr_auc"])["epoch"])
                self.assertEqual(model_summary["best_validation_roc_auc_epoch_first"],
                                 max(curve, key=lambda row: row["validation_roc_auc"])["epoch"])
                self.assertEqual(model_summary["selected_checkpoint_epoch"], metrics["selected_epoch"])
                self.assertEqual(model_summary["selected_validation_f1_threshold"], metrics["metrics"]["threshold"])
                with (output / model / "validation_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                    predictions = list(csv.DictReader(stream))
                self.assertEqual([row["nodeid"] for row in predictions], validation_ids)
                self.assertNotIn("test", config)
            self.assertTrue((output / "epoch_budget_sensitivity_summary.json").is_file())
            with self.assertRaises(FileExistsError):
                run_epoch_budget_sensitivity(data_root=data, output_dir=output, device_name="cpu")


if __name__ == "__main__":
    unittest.main()
