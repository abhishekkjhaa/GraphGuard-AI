from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.graph import run_amlsim_mlp_convergence_90 as experiment


class MLPConvergence90Tests(unittest.TestCase):
    def test_reference_split_and_feature_hashes_are_fixed(self) -> None:
        self.assertEqual(experiment.SEED, 2027)
        self.assertEqual(experiment.SPLIT_SEED, 2027)
        self.assertEqual(
            experiment.REFERENCE_SPLIT_SHA256,
            "4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2",
        )
        self.assertEqual(
            experiment.REFERENCE_FEATURES_SHA256,
            "d88bcd2afee7c46a925f5391f21b8dd97f6d29289a7af06110bf75c0b2e01efd",
        )
        self.assertEqual(
            experiment.REFERENCE_TRAIN_VALIDATION_LABELS_SHA256,
            "5dc1b7772dcb899ed81cbc7812be506dab699956b8ea419465894ddecd7146c4",
        )
        self.assertEqual(len(experiment.PRIMARY_FEATURES), 19)

    def _fixture(self, root: Path) -> tuple[Path, Path, Path, Path, str]:
        data = root / "safe_bundle"
        data.mkdir()
        names = list(experiment.PRIMARY_FEATURES)
        schema = data / "feature_schema_v2.json"
        schema.write_text(json.dumps({
            "primary_feature_columns": names,
            "experimental_proxy_sensitivity_columns": [
                "repeated_in_pair_rows", "repeated_out_pair_rows",
                "exact_duplicate_in_rows", "exact_duplicate_out_rows",
            ],
        }), encoding="utf-8")
        train_ids = [f"n{i:02d}" for i in range(12)]
        validation_ids = [f"n{i:02d}" for i in range(12, 20)]
        manifest = data / "split_manifest_kaggle.json"
        split_digest = "fixture-split-digest"
        manifest.write_text(json.dumps({
            "manifest_version": 2,
            "split_name": "v2_stratified_random_node_split",
            "seed": 2027,
            "assignments_sha256": split_digest,
            "node_ids_by_split": {"train": train_ids, "validation": validation_ids},
        }), encoding="utf-8")
        features = data / "primary_account_features_v2.csv"
        with features.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["nodeid", *names])
            for i, node_id in enumerate(train_ids + validation_ids):
                writer.writerow([node_id, *[((i + 1) * (j + 3) % 23) / 7 for j in range(19)]])
        labels = data / "train_validation_labels.csv"
        with labels.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["nodeid", "isFraud"])
            for i, node_id in enumerate(train_ids):
                writer.writerow([node_id, i % 2])
            for i, node_id in enumerate(validation_ids):
                writer.writerow([node_id, i % 2])
            # An out-of-split label that must be skipped without value parsing.
            writer.writerow(["heldout-do-not-parse", "not-a-label"])
        return manifest, schema, features, labels, split_digest

    def test_uses_mlp_trainer_and_records_curves_checkpoint_and_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, schema, features, labels, split_digest = self._fixture(root)
            feature_hash = hashlib.sha256(features.read_bytes()).hexdigest()
            with patch.object(experiment, "REFERENCE_SPLIT_SHA256", split_digest), \
                 patch.object(experiment, "REFERENCE_FEATURES_SHA256", feature_hash), \
                 patch.object(experiment, "REFERENCE_TRAIN_VALIDATION_LABELS_SHA256", experiment.sha256_json({
                     "train": {f"n{i:02d}": i % 2 for i in range(12)},
                     "validation": {f"n{i:02d}": (i - 12) % 2 for i in range(12, 20)},
                 })):
                output = root / "mlp_convergence_90"
                result = experiment.run_mlp_convergence_90(
                    data_root=manifest.parent, output_dir=output, device_name="cpu", seed=42
                )

            config = json.loads((output / "self_only_mlp" / "run_config.json").read_text())
            summary = result["summary"]
            self.assertEqual(summary["experiment"], f"{experiment.EXPERIMENT_NAME}_seed42")
            self.assertEqual(summary["reference_experiment"], experiment.REFERENCE_EXPERIMENT)
            self.assertEqual(config["epochs"], 90)
            self.assertEqual(config["epoch_budget_limit"], 90)
            self.assertEqual(config["patience"], 10)
            self.assertEqual(config["seed"], 42)
            self.assertEqual(config["split_seed"], 2027)
            self.assertEqual(summary["seed"], 42)
            self.assertEqual(summary["split_seed"], 2027)
            self.assertEqual(config["feature_names"], list(experiment.PRIMARY_FEATURES))
            self.assertEqual(config["split_assignments_sha256"], split_digest)
            self.assertEqual(config["architecture"], "two-hidden-layer self-only MLP; no graph message passing")
            self.assertEqual(config["hidden_channels"], 48)
            self.assertEqual(config["dropout"], 0.1)
            self.assertEqual(config["learning_rate"], 1e-3)
            self.assertEqual(config["weight_decay"], 1e-4)
            self.assertEqual(config["class_weight"], "balanced")
            self.assertEqual(summary["split_assignments_sha256"], split_digest)
            self.assertFalse(summary["test_split_membership_accessed"])
            self.assertFalse(summary["test_labels_parsed"])
            self.assertFalse(config["test_split_membership_accessed"])
            self.assertFalse(config["test_labels_parsed"])

            with (output / "self_only_mlp" / "training_log.jsonl").open(encoding="utf-8") as stream:
                curve = [json.loads(line) for line in stream]
            self.assertTrue(1 <= len(curve) <= 90)
            self.assertTrue(all({"train_loss", "validation_pr_auc", "validation_roc_auc"} <= row.keys()
                                for row in curve))
            self.assertEqual(
                summary["best_validation_pr_auc_epochs"],
                [row["epoch"] for row in curve if row["validation_pr_auc"] == max(r["validation_pr_auc"] for r in curve)],
            )
            self.assertEqual(
                summary["best_validation_roc_auc_epochs"],
                [row["epoch"] for row in curve if row["validation_roc_auc"] == max(r["validation_roc_auc"] for r in curve)],
            )
            self.assertEqual(summary["selected_checkpoint_epoch"], result["training"]["selected_epoch"])
            self.assertEqual(summary["predeclared_targets"], experiment.TARGETS)
            selected_metrics = summary["selected_validation_metrics"]
            self.assertEqual(
                summary["targets_met"]["validation_pr_auc"],
                selected_metrics["pr_auc_average_precision"] >= experiment.TARGETS["minimum_validation_pr_auc"],
            )
            self.assertEqual(
                summary["roc_auc_deterioration_vs_reference"],
                experiment.REFERENCE_MLP_METRICS["roc_auc"] - selected_metrics["roc_auc"],
            )
            self.assertEqual(
                summary["targets_met"]["roc_auc_deterioration"],
                summary["roc_auc_deterioration_vs_reference"]
                <= experiment.TARGETS["maximum_absolute_validation_roc_auc_deterioration"],
            )
            self.assertEqual(
                summary["targets_met"]["validation_f1"],
                selected_metrics["f1"] >= experiment.TARGETS["minimum_validation_f1"],
            )
            normalization = json.loads((output / "self_only_mlp" / "feature_normalization.json").read_text())
            self.assertEqual(normalization["fit_scope"], "training node indices only")
            self.assertTrue((output / "convergence_summary.json").is_file())
            self.assertTrue((output / "experiment_config.json").is_file())
            with self.assertRaises(FileExistsError):
                experiment.run_mlp_convergence_90(data_root=manifest.parent, output_dir=output, device_name="cpu")


if __name__ == "__main__":
    unittest.main()
