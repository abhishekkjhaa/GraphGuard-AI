"""CPU tests for the controlled AMLSim self-only MLP vs GraphSAGE comparison."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.graph.compare_amlsim_self_only_vs_graphsage import (
    run_comparison,
    train_mlp_one_epoch,
)
from src.graph.models.graphsage import DirectedGraphSAGE
from src.graph.models.self_only_mlp import SelfOnlyMLP
from src.graph.train_amlsim_graphsage import select_f1_threshold, validation_metrics


class SelfOnlyMLPTests(unittest.TestCase):
    def test_forward_logits_and_parameter_count_match_graphsage_capacity(self) -> None:
        mlp = SelfOnlyMLP(in_channels=19, hidden_channels=48, dropout=0.1)
        sage = DirectedGraphSAGE(in_channels=19, hidden_channels=16, dropout=0.1)
        self.assertEqual(sum(p.numel() for p in mlp.parameters()), 3361)
        self.assertEqual(sum(p.numel() for p in sage.parameters()), 3377)
        logits = mlp(torch.randn(7, 19))
        self.assertEqual(tuple(logits.shape), (7,))
        self.assertTrue(torch.isfinite(logits).all())

    def test_mlp_training_step_uses_training_indices_and_returns_finite_loss(self) -> None:
        torch.manual_seed(44)
        x = torch.randn(6, 19)
        model = SelfOnlyMLP(19, 48, 0.1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        indices = torch.tensor([0, 2, 4], dtype=torch.long)
        labels = torch.tensor([0.0, 1.0, 0.0])
        loss = train_mlp_one_epoch(
            model, x, indices, labels, optimizer,
            torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0)),
        )
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_shared_validation_metrics_and_threshold(self) -> None:
        y = np.asarray([0, 0, 1, 1], dtype=np.int64)
        scores = np.asarray([0.05, 0.2, 0.7, 0.9], dtype=np.float64)
        threshold = select_f1_threshold(y, scores)
        metrics = validation_metrics(y, scores, threshold)
        self.assertEqual(metrics["pr_auc_average_precision"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["false_positive_rate"], 0.0)

    def test_cpu_comparison_writes_independent_outputs_without_test_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "safe_bundle"
            data.mkdir()
            names = [f"feature_{index}" for index in range(19)]
            (data / "feature_schema_v2.json").write_text(json.dumps({
                "primary_feature_columns": names,
                "experimental_proxy_sensitivity_columns": [
                    "repeated_in_pair_rows", "repeated_out_pair_rows",
                    "exact_duplicate_in_rows", "exact_duplicate_out_rows",
                ],
            }), encoding="utf-8")
            with (data / "primary_account_features_v2.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["nodeid", *names])
                for index in range(7):
                    writer.writerow([f"n{index}", *[index * (j + 1) + (index % 2) for j in range(19)]])
            (data / "split_manifest_kaggle.json").write_text(json.dumps({
                "manifest_version": 2,
                "split_name": "v2_stratified_random_node_split",
                "seed": 2027,
                "assignments_sha256": "test-fixture-digest",
                "node_ids_by_split": {
                    "train": ["n0", "n1", "n2", "n3"],
                    "validation": ["n4", "n5"],
                },
            }), encoding="utf-8")
            (data / "transactions.csv").write_text(
                "sourceNodeId,targetNodeId,value,time\nn0,n1,10,1\nn0,n1,12,2\nn2,n3,4,1\nn5,n6,2,2\n",
                encoding="utf-8",
            )
            (data / "train_validation_labels.csv").write_text(
                "nodeid,isFraud\nn0,0\nn1,1\nn2,0\nn3,1\nn4,0\nn5,1\n",
                encoding="utf-8",
            )
            output = root / "comparison"
            result = run_comparison(data_root=data, output_dir=output, epochs=2, patience=2, seed=2027, device_name="cpu")

            self.assertTrue((output / "comparison.json").is_file())
            self.assertTrue((output / "comparison.csv").is_file())
            self.assertTrue((output / "self_only_mlp" / "best_checkpoint.pt").is_file())
            self.assertTrue((output / "graphsage" / "best_checkpoint.pt").is_file())
            self.assertEqual(len(result["results"]), 2)
            self.assertEqual(result["results"][0]["parameter_count"], 3361)
            self.assertEqual(result["results"][1]["parameter_count"], 3377)
            self.assertFalse(result["shared_settings"]["test_split_membership_accessed"])
            self.assertFalse(result["shared_settings"]["test_labels_parsed"])
            self.assertEqual(
                (output / "self_only_mlp" / "feature_normalization.json").read_text(encoding="utf-8"),
                (output / "graphsage" / "feature_normalization.json").read_text(encoding="utf-8"),
            )
            for arm in ("self_only_mlp", "graphsage"):
                predictions = (output / arm / "validation_predictions.csv").read_text(encoding="utf-8")
                self.assertIn("n4", predictions)
                self.assertNotIn("n6", predictions)


if __name__ == "__main__":
    unittest.main()
