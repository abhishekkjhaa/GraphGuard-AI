"""Small CPU-only tests for directed AMLSim GraphSAGE data and model behavior."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.graph.models.graphsage import DirectedGraphSAGE, directional_edge_indices
from src.graph.train_amlsim_graphsage import (
    build_transaction_edge_index,
    fit_train_feature_normalizer,
    load_train_validation_labels,
    run_training,
    select_f1_threshold,
    train_one_epoch,
    validation_metrics,
)
from src.graph.prepare_amlsim_graphsage_kaggle_bundle import build_kaggle_bundle
from src.graph.kaggle_graphsage_preflight import DEFAULT_DATA_ROOT, REQUIRED_FILES, _validate_edges, check_bundle


ROOT = Path(__file__).resolve().parents[1]


class DirectedGraphSAGETests(unittest.TestCase):
    def test_edge_index_keeps_sender_receiver_direction(self) -> None:
        # Transactions: 0->1 and 1->2. Incoming for node 1 is from 0;
        # outgoing messages are computed from the reversed index, so 2 sees 1.
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        inbound, outbound = directional_edge_indices(edge_index, num_nodes=3)
        self.assertTrue(torch.equal(inbound, torch.tensor([[0, 1], [1, 2]])))
        self.assertTrue(torch.equal(outbound, torch.tensor([[1, 2], [0, 1]])))

    def test_transaction_loader_preserves_repeated_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "transactions.csv"
            path.write_text(
                "sourceNodeId,targetNodeId,value,time\na,b,10,1\na,b,10,1\nb,a,5,2\n",
                encoding="utf-8",
            )
            edge_index = build_transaction_edge_index(path, {"a": 0, "b": 1})
        self.assertEqual(edge_index.shape, (2, 3))
        self.assertTrue(torch.equal(edge_index, torch.tensor([[0, 0, 1], [1, 1, 0]])))

    def test_training_label_loader_skips_excluded_target_cells(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "labels.csv"
            path.write_text(
                "nodeid,isFraud\ntrain-a,1\nvalid-a,0\ntest-a,MALFORMED_TEST_LABEL\n",
                encoding="utf-8",
            )
            train, validation = load_train_validation_labels(path, ["train-a"], ["valid-a"])
        self.assertEqual(train, {"train-a": 1})
        self.assertEqual(validation, {"valid-a": 0})

    def test_normalization_uses_training_nodes_only(self) -> None:
        x = np.asarray([[0.0, 10.0], [2.0, 14.0], [1_000_000.0, -1_000_000.0]], dtype=np.float32)
        normalized, mean, scale = fit_train_feature_normalizer(x, [0, 1])
        np.testing.assert_allclose(mean, [1.0, 12.0])
        np.testing.assert_allclose(scale, [1.0, 2.0])
        self.assertGreater(abs(float(normalized[2, 0])), 100_000)

    def test_primary_schema_contains_only_approved_19_features(self) -> None:
        schema_path = ROOT / "data" / "processed" / "amlsim" / "benchmark_v2" / "feature_schema_v2.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        columns = set(schema["primary_feature_columns"])
        experimental = set(schema["experimental_proxy_sensitivity_columns"])
        self.assertEqual(len(columns), 19)
        self.assertFalse(columns & experimental)
        self.assertFalse(columns & {"isFraud", "fraudStep", "nodeid"})

    def test_kaggle_preflight_uses_exact_path_and_seven_file_contract(self) -> None:
        self.assertEqual(DEFAULT_DATA_ROOT.as_posix(), "/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe")
        self.assertEqual(len(REQUIRED_FILES), 7)
        self.assertIn("bundle_manifest.json", REQUIRED_FILES)
        self.assertIn("README.md", REQUIRED_FILES)

    def test_preflight_rejects_graph_edges_with_unknown_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "transactions.csv"
            path.write_text("sourceNodeId,targetNodeId,value,time\nunknown,b,5,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                _validate_edges(path, {"a", "b"})

    def test_cpu_smoke_forward_backward_and_validation_metrics(self) -> None:
        torch.manual_seed(81)
        x = torch.randn(6, 19, dtype=torch.float32)
        # Include repeated 0->1 events and an isolated account (node 5).
        edges = torch.tensor([[0, 0, 2, 3], [1, 1, 1, 2]], dtype=torch.long)
        train_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        train_labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
        model = DirectedGraphSAGE(in_channels=19, hidden_channels=8, dropout=0.2)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = train_one_epoch(
            model, x, edges, train_indices, train_labels, optimizer,
            torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0)),
        )
        self.assertTrue(np.isfinite(loss))
        model.eval()
        with torch.no_grad():
            logits = model(x, edges)
        self.assertEqual(tuple(logits.shape), (6,))
        val_y = np.asarray([0, 0, 1, 1], dtype=np.int64)
        scores = np.asarray([0.1, 0.3, 0.7, 0.9], dtype=np.float64)
        threshold = select_f1_threshold(val_y, scores)
        metrics = validation_metrics(val_y, scores, threshold)
        self.assertTrue({"pr_auc_average_precision", "roc_auc", "precision", "recall", "f1", "false_positive_rate", "confusion_matrix"}.issubset(metrics))

    def test_seeded_cpu_model_is_reproducible(self) -> None:
        x = torch.arange(95, dtype=torch.float32).reshape(5, 19) / 10
        edges = torch.tensor([[0, 0, 2, 3], [1, 1, 1, 2]], dtype=torch.long)
        outputs = []
        for _ in range(2):
            torch.manual_seed(101)
            model = DirectedGraphSAGE(19, hidden_channels=8, dropout=0.25)
            model.eval()
            with torch.no_grad():
                outputs.append(model(x, edges))
        self.assertTrue(torch.equal(outputs[0], outputs[1]))

    def test_tiny_training_run_writes_checkpoint_log_and_validation_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            benchmark = root / "benchmark_v2"
            graph = root / "graph"
            output = root / "model_run"
            benchmark.mkdir()
            graph.mkdir()
            columns = [f"feature_{index}" for index in range(19)]
            (benchmark / "schema.json").write_text(json.dumps({
                "primary_feature_columns": columns,
                "experimental_proxy_sensitivity_columns": ["repeated_in_pair_rows", "repeated_out_pair_rows", "exact_duplicate_in_rows", "exact_duplicate_out_rows"],
            }), encoding="utf-8")
            with (benchmark / "features.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["nodeid", *columns])
                for index in range(7):
                    writer.writerow([f"n{index}", *[index + feature_index / 10 for feature_index in range(19)]])
            (benchmark / "split.json").write_text(json.dumps({
                "manifest_version": 2,
                "split_name": "v2_stratified_random_node_split",
                "seed": 2027,
                "assignments_sha256": "synthetic-fixture-digest",
                "node_ids_by_split": {"train": ["n0", "n1", "n2", "n3"], "validation": ["n4", "n5"], "test": ["n6"]},
            }), encoding="utf-8")
            (graph / "transactions.csv").write_text(
                "sourceNodeId,targetNodeId,value,time\nn0,n1,10,1\nn0,n1,12,2\nn2,n3,4,1\n",
                encoding="utf-8",
            )
            (graph / "labels.csv").write_text(
                "nodeid,isFraud\nn0,0\nn1,1\nn2,0\nn3,1\nn4,0\nn5,1\nn6,DO_NOT_PARSE\n",
                encoding="utf-8",
            )
            kwargs = {
                "manifest_path": benchmark / "split.json",
                "schema_path": benchmark / "schema.json",
                "features_path": benchmark / "features.csv",
                "transactions_path": graph / "transactions.csv",
                "labels_path": graph / "labels.csv",
                "output_dir": output,
                "hidden_channels": 4,
                "dropout": 0.1,
                "epochs": 2,
                "patience": 2,
                "class_weight": "balanced",
                "seed": 7,
                "device_name": "cpu",
            }
            result = run_training(**kwargs)
            self.assertEqual(result["config"]["transaction_rows"], 3)
            self.assertEqual(result["config"]["repeated_edge_rows_preserved"], 1)
            self.assertTrue((output / "best_checkpoint.pt").is_file())
            self.assertTrue((output / "latest_checkpoint.pt").is_file())
            self.assertTrue((output / "training_log.jsonl").is_file())
            self.assertTrue((output / "validation_metrics.json").is_file())
            prediction_text = (output / "validation_predictions.csv").read_text(encoding="utf-8")
            self.assertIn("n4", prediction_text)
            self.assertNotIn("n6", prediction_text)
            resumed = run_training(**kwargs, resume=True)
            self.assertEqual(resumed["selected_epoch"], result["selected_epoch"])

    def test_kaggle_bundle_omits_test_ids_counts_and_target_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            benchmark, graph, output = root / "benchmark", root / "graph", root / "kaggle_bundle"
            benchmark.mkdir()
            graph.mkdir()
            columns = [f"feature_{index}" for index in range(19)]
            (benchmark / "schema.json").write_text(json.dumps({
                "primary_feature_columns": columns,
                "experimental_proxy_sensitivity_columns": ["repeated_in_pair_rows", "repeated_out_pair_rows", "exact_duplicate_in_rows", "exact_duplicate_out_rows"],
            }), encoding="utf-8")
            with (benchmark / "features.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["nodeid", *columns])
                for index in range(5):
                    writer.writerow([f"n{index}", *[index + feature_index for feature_index in range(19)]])
            (benchmark / "split.json").write_text(json.dumps({
                "manifest_version": 2,
                "split_name": "v2_stratified_random_node_split",
                "seed": 2027,
                "assignments_sha256": "fixture-digest",
                "node_ids_by_split": {"train": ["n0", "n1"], "validation": ["n2", "n3"], "test": ["n4"]},
                "class_counts_by_split": {"test": {"0": 1, "1": 0}},
            }), encoding="utf-8")
            (graph / "transactions.csv").write_text(
                "sourceNodeId,targetNodeId,value,time\nn0,n1,10,1\nn1,n4,12,2\n", encoding="utf-8"
            )
            (graph / "labels.csv").write_text(
                "nodeid,isFraud\nn0,0\nn1,1\nn2,0\nn3,1\nn4,SECRET_TEST_TARGET\n", encoding="utf-8"
            )
            bundle = build_kaggle_bundle(
                manifest_path=benchmark / "split.json", schema_path=benchmark / "schema.json",
                features_path=benchmark / "features.csv", transactions_path=graph / "transactions.csv",
                labels_path=graph / "labels.csv", output_dir=output,
            )
            safe_manifest = json.loads((bundle / "split_manifest_kaggle.json").read_text(encoding="utf-8"))
            label_content = (bundle / "train_validation_labels.csv").read_text(encoding="utf-8")
            self.assertEqual(set(safe_manifest["node_ids_by_split"]), {"train", "validation"})
            self.assertNotIn("class_counts_by_split", safe_manifest)
            self.assertNotIn("n4", label_content)
            self.assertNotIn("SECRET_TEST_TARGET", label_content)
            self.assertFalse((bundle / "node_labels.csv").exists())
            self.assertTrue((bundle / "transactions.csv").is_file())
            checked = check_bundle(bundle)
            self.assertFalse(checked["test_ids_or_labels_present"])
            self.assertEqual(checked["label_rows"], 4)
            self.assertEqual(checked["required_file_count"], 7)
            self.assertEqual(checked["edge_integrity"]["transaction_rows"], 2)
            self.assertEqual(checked["edge_integrity"]["missing_endpoint_rows"], 0)
            (bundle / "node_labels.csv").write_text("nodeid,isFraud\nn4,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                check_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
