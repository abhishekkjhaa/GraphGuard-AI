"""V2 feature quarantine, split, and target-mask tests using synthetic fixtures only."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "graph"))

import build_amlsim_v2_features as v2_features
import create_amlsim_v2_splits as v2_splits
from create_amlsim_splits import validate_node_id_lists


class V2FeatureGroupTests(unittest.TestCase):
    def test_primary_and_experimental_groups_are_disjoint_and_complete(self) -> None:
        experimental = set(v2_features.EXPERIMENTAL_PROXY_FEATURES)
        primary = set(v2_features.PRIMARY_FEATURES)
        all_features = set(v2_features.ALL_V1_FEATURES)
        self.assertEqual(len(primary), 19)
        self.assertEqual(len(experimental), 4)
        self.assertFalse(primary & experimental)
        self.assertEqual(primary | experimental, all_features)
        self.assertEqual(experimental, {
            "repeated_in_pair_rows", "repeated_out_pair_rows",
            "exact_duplicate_in_rows", "exact_duplicate_out_rows",
        })

    def test_rows_keep_join_key_but_not_target_or_proxy_in_primary(self) -> None:
        source = {"nodeid": "a", **{name: index for index, name in enumerate(v2_features.ALL_V1_FEATURES)}}
        primary, experimental = v2_features.split_feature_groups([source])
        self.assertEqual(set(primary[0]), {"nodeid", *v2_features.PRIMARY_FEATURES})
        self.assertEqual(set(experimental[0]), {"nodeid", *v2_features.EXPERIMENTAL_PROXY_FEATURES})
        self.assertNotIn("isFraud", primary[0])
        self.assertNotIn("fraudStep", primary[0])
        for name in v2_features.EXPERIMENTAL_PROXY_FEATURES:
            self.assertNotIn(name, primary[0])
            self.assertIn(name, experimental[0])

    def test_schema_marks_proxy_candidates_and_training_only_preprocessing(self) -> None:
        # The schema reads hashes of safe node/transaction inputs only.
        schema = v2_features.build_v2_feature_schema()
        self.assertEqual(schema["primary_feature_count"], 19)
        self.assertEqual(schema["experimental_feature_count"], 4)
        by_name = {entry["name"]: entry for entry in schema["features"]}
        for name in v2_features.EXPERIMENTAL_PROXY_FEATURES:
            self.assertEqual(by_name[name]["feature_group"], "experimental_proxy_sensitivity")
            self.assertIn("candidate simulator-label proxy", by_name[name]["proxy_review"])
        self.assertIn("training rows only", schema["preprocessing"])


class V2SplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = {str(i): int(i % 4 == 0) for i in range(80)}

    def test_new_stratified_split_is_deterministic_and_exhaustive(self) -> None:
        hashes = {"node_labels.csv": "fixture", "transactions.csv": "fixture"}
        first = v2_splits.make_v2_stratified_manifest(self.labels, 2027, hashes)
        second = v2_splits.make_v2_stratified_manifest(self.labels, 2027, hashes)
        self.assertEqual(first, second)
        self.assertEqual(first["manifest_version"], 2)
        split_lists = first["node_ids_by_split"]
        validate_node_id_lists(self.labels, split_lists)
        self.assertEqual(first["class_counts_by_split"]["train"], {"total": 48, "negative": 36, "positive": 12})
        self.assertEqual(first["class_counts_by_split"]["validation"], {"total": 16, "negative": 12, "positive": 4})
        self.assertEqual(first["class_counts_by_split"]["test"], {"total": 16, "negative": 12, "positive": 4})
        self.assertTrue(first["labels_are_not_serialized_per_node"])

    def test_training_mask_hides_validation_and_test_labels(self) -> None:
        manifest = v2_splits.make_v2_stratified_manifest(self.labels, 2027, {})
        assignments = {node: split for split, nodes in manifest["node_ids_by_split"].items() for node in nodes}
        visible = v2_splits.mask_labels_for_training(self.labels, assignments)
        for node, split in assignments.items():
            self.assertEqual(visible[node], self.labels[node] if split == "train" else None)
        self.assertTrue(all(visible[n] is None for n, split in assignments.items() if split != "train"))

    def test_community_manifest_is_whole_grouped_and_explicitly_not_edge_disjoint(self) -> None:
        labels = {str(i): int(i % 3 == 0) for i in range(72)}
        edges = []
        for start in range(0, 72, 6):
            nodes = [str(i) for i in range(start, start + 6)]
            edges.extend((nodes[i], nodes[j]) for i in range(6) for j in range(i + 1, 6))
        manifest = v2_splits.make_v2_community_manifest(labels, edges, seed=8, input_hashes={})
        self.assertFalse(manifest["edge_disjoint"])
        self.assertIn("does not mask cross-partition edges", manifest["edge_policy"])
        assignments = {node: split for split, members in manifest["node_ids_by_split"].items() for node in members}
        validate_node_id_lists(labels, manifest["node_ids_by_split"])
        for community in manifest["community_detection"]["community_membership"]:
            self.assertEqual(len({assignments[node] for node in community}), 1)

    def test_existing_primary_manifest_blocks_any_label_reload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            output.mkdir()
            (output / "stratified_split_manifest_v2.json").write_text("sealed\n", encoding="utf-8")
            # data_dir deliberately lacks node_labels.csv; the guard must run before any label read.
            with self.assertRaisesRegex(FileExistsError, "refusing to reopen source labels"):
                v2_splits.create_v2_manifests(Path(directory) / "missing-data", output, seed=2027)

    def test_manifest_contains_no_per_node_target_values(self) -> None:
        manifest = v2_splits.make_v2_stratified_manifest(self.labels, 2027, {})
        self.assertNotIn("labels_by_node", manifest)
        self.assertNotIn("target_by_node", manifest)
        self.assertEqual(set(manifest["node_ids_by_split"]), {"train", "validation", "test"})

    def test_generator_writes_community_then_primary_on_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "source"
            output = Path(directory) / "out"
            data.mkdir()
            with (data / "node_labels.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f); writer.writerow(["nodeid", "isFraud"])
                writer.writerows((str(i), int(i % 3 == 0)) for i in range(72))
            with (data / "transactions.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f); writer.writerow(["sourceNodeId", "targetNodeId", "value", "time"])
                for start in range(0, 72, 6):
                    group = [str(i) for i in range(start, start + 6)]
                    writer.writerows((group[i], group[j], "1", "1") for i in range(6) for j in range(i + 1, 6))
            primary_path, community_path = v2_splits.create_v2_manifests(data, output, seed=2027)
            self.assertTrue(primary_path.is_file() and community_path.is_file())
            primary_manifest = json.loads(primary_path.read_text(encoding="utf-8"))
            self.assertEqual(primary_manifest["manifest_version"], 2)
            # Both manifests contain memberships and aggregate counts, not label rows.
            self.assertNotIn("labels_by_node", primary_manifest)
            self.assertTrue(primary_manifest["labels_are_not_serialized_per_node"])


if __name__ == "__main__":
    unittest.main()
