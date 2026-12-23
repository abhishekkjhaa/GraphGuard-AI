"""Tests for AMLSim split and feature preparation integrity (no model training)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "graph"))

import build_amlsim_features as features
import create_amlsim_splits as splits


class StratifiedSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = {str(index): int(index % 4 == 0) for index in range(40)}

    def test_split_is_deterministic_and_class_stratified(self) -> None:
        first = splits.make_stratified_assignments(self.labels, seed=123)
        second = splits.make_stratified_assignments(self.labels, seed=123)
        self.assertEqual(first, second)
        counts = splits.validate_assignments(self.labels, first, stratified=True)
        self.assertEqual({name: counts[name]["total"] for name in splits.RATIOS},
                         {"train": 24, "validation": 8, "test": 8})
        self.assertEqual({name: counts[name]["positive"] for name in splits.RATIOS},
                         {"train": 6, "validation": 2, "test": 2})
        self.assertEqual({name: counts[name]["negative"] for name in splits.RATIOS},
                         {"train": 18, "validation": 6, "test": 6})

    def test_manifest_membership_is_exclusive_and_exhaustive(self) -> None:
        assignment = splits.make_stratified_assignments(self.labels, seed=9)
        lists = {name: sorted(node for node, part in assignment.items() if part == name) for name in splits.RATIOS}
        splits.validate_node_id_lists(self.labels, lists)
        broken = {name: list(ids) for name, ids in lists.items()}
        broken["test"].append(broken["train"][0])
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            splits.validate_node_id_lists(self.labels, broken)

    def test_assignment_validation_rejects_missing_nodes(self) -> None:
        assignment = splits.make_stratified_assignments(self.labels, seed=9)
        assignment.pop(next(iter(assignment)))
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            splits.validate_assignments(self.labels, assignment)

    def test_validation_and_test_labels_are_masked(self) -> None:
        assignment = splits.make_stratified_assignments(self.labels, seed=42)
        visible = splits.mask_labels_for_training(self.labels, assignment)
        self.assertEqual(set(visible), set(self.labels))
        for node_id, partition in assignment.items():
            self.assertEqual(visible[node_id], self.labels[node_id] if partition == "train" else None)


class CommunitySplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = {str(node): int(node % 3 == 0) for node in range(72)}
        self.edges: list[tuple[str, str]] = []
        for start in range(0, 72, 6):
            members = [str(node) for node in range(start, start + 6)]
            self.edges.extend((members[i], members[j]) for i in range(6) for j in range(i + 1, 6))

    def test_louvain_detection_is_deterministic_and_label_blind(self) -> None:
        first = splits.detect_communities(self.labels, self.edges, seed=17)
        second = splits.detect_communities(self.labels, self.edges, seed=17)
        self.assertEqual(first, second)
        changed_labels = {node_id: 1 - label for node_id, label in self.labels.items()}
        self.assertEqual(first, splits.detect_communities(changed_labels, self.edges, seed=17))

    def test_group_assignment_keeps_each_community_whole(self) -> None:
        communities = splits.detect_communities(self.labels, self.edges, seed=17)
        assignments = splits.make_community_assignments(self.labels, communities, seed=17)
        counts = splits.validate_assignments(self.labels, assignments)
        self.assertEqual(set(assignments), set(self.labels))
        self.assertTrue(all(counts[name]["total"] > 0 for name in splits.RATIOS))
        for community in communities:
            self.assertEqual(len({assignments[node] for node in community}), 1)

    def test_community_manifest_marks_detection_and_label_use(self) -> None:
        manifest = splits.build_community_manifest(self.labels, self.edges, seed=17, input_hashes={})
        self.assertTrue(manifest["community_detection"]["label_blind"])
        self.assertIn("after community detection", manifest["group_allocation"])
        listed = [node for values in manifest["node_ids_by_split"].values() for node in values]
        self.assertEqual(sorted(listed), sorted(self.labels))


class FeaturePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.node_features = [
            {"nodeid": "1", "init_balance": "10"}, {"nodeid": "2", "init_balance": "20"},
            {"nodeid": "3", "init_balance": "30"}, {"nodeid": "4", "init_balance": "40"},
        ]
        self.transactions = [
            {"sourceNodeId": "1", "targetNodeId": "2", "value": "5.0", "time": "1"},
            {"sourceNodeId": "1", "targetNodeId": "2", "value": "5.0", "time": "1"},
            {"sourceNodeId": "2", "targetNodeId": "1", "value": "3.0", "time": "2"},
            {"sourceNodeId": "1", "targetNodeId": "3", "value": "7.0", "time": "3"},
            {"sourceNodeId": "3", "targetNodeId": "3", "value": "2.0", "time": "4"},
        ]

    def test_features_are_deterministic_and_aggregates_are_correct(self) -> None:
        first = features.build_feature_rows(self.node_features, self.transactions)
        self.assertEqual(first, features.build_feature_rows(self.node_features, self.transactions))
        by_id = {row["nodeid"]: row for row in first}
        self.assertEqual(by_id["1"]["out_tx_count"], 3)
        self.assertEqual(by_id["1"]["in_tx_count"], 1)
        self.assertEqual(by_id["1"]["out_unique_counterparties"], 2)
        self.assertEqual(by_id["1"]["reciprocal_counterparties"], 1)
        self.assertEqual(by_id["1"]["repeated_out_pair_rows"], 1)
        self.assertEqual(by_id["1"]["exact_duplicate_out_rows"], 1)
        self.assertEqual(by_id["1"]["first_seen_step"], 1)
        self.assertEqual(by_id["1"]["last_seen_step"], 3)
        self.assertEqual(by_id["3"]["self_loop_count"], 1)
        self.assertEqual(by_id["4"]["total_tx_count"], 0)
        self.assertEqual(by_id["4"]["first_seen_step"], -1)

    def test_schema_documents_every_feature_and_excludes_targets(self) -> None:
        schema = features.feature_schema()
        names = {item["name"] for item in schema["features"]}
        self.assertEqual(names, set(features.FEATURES))
        self.assertTrue(all(not item["target_derived"] for item in schema["features"]))
        self.assertFalse(names & {"isFraud", "fraudStep", "nodeid"})
        self.assertIn("fraudStep", schema["excluded_input_fields"])
        self.assertIn("isFraud", schema["excluded_input_fields"])
        self.assertIn("terminal", schema["availability"])

    def test_builder_rejects_label_and_fraudstep_columns(self) -> None:
        for forbidden in ("isFraud", "fraudStep"):
            contaminated = [{"nodeid": "1", "init_balance": "10", forbidden: "1"}]
            with self.assertRaisesRegex(ValueError, "only nodeid/init_balance"):
                features.build_feature_rows(contaminated, [])

    def test_builder_rejects_unknown_endpoints_and_invalid_numeric_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown transaction endpoint"):
            features.build_feature_rows(self.node_features, [
                {"sourceNodeId": "1", "targetNodeId": "99", "value": "1", "time": "1"}
            ])
        with self.assertRaisesRegex(ValueError, "Non-finite init_balance"):
            features.build_feature_rows([{"nodeid": "1", "init_balance": "nan"}], [])


if __name__ == "__main__":
    unittest.main()
