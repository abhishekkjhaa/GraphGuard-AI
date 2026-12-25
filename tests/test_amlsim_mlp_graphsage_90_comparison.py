from __future__ import annotations

import tempfile
import hashlib
import json
import os
import stat
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

from src.graph import run_amlsim_mlp_graphsage_90_comparison as experiment


class Paired90ComparisonTests(unittest.TestCase):
    def test_runs_only_graphsage_for_four_matched_seeds_and_emits_paired_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "safe"
            data.mkdir()
            for name in ("split_manifest_kaggle.json", "feature_schema_v2.json", "primary_account_features_v2.csv", "transactions.csv", "train_validation_labels.csv"):
                (data / name).write_text("fixture", encoding="utf-8")
            out = root / "paired"
            mlp_rows = {seed: {"selected_epoch": 90, "pr_auc_average_precision": .70, "roc_auc": .89, "f1": .68, "threshold": .7} for seed in experiment.SEEDS}

            def fake_graph(**kwargs):
                return {"selected_epoch": 80, "config": {"seed": kwargs["seed"], "split_seed": 2027, "split_assignments_sha256": experiment.SPLIT_SHA, "feature_names": experiment.FEATURES, "epochs": 90, "patience": 10, "hidden_channels": 16, "dropout": .1, "learning_rate": .001, "weight_decay": .0001, "class_weight": "balanced", "training_positive_weight": 10.090573012939002}, "validation_metrics": {"pr_auc_average_precision": .73, "roc_auc": .90, "f1": .70, "threshold": .65}}

            with patch.object(experiment, "load_mlp_results", return_value=mlp_rows), patch.object(experiment, "_preflight_safe_bundle"), patch.object(experiment.sage, "run_training", side_effect=fake_graph) as train:
                summary = experiment.run(data_root=data, mlp_root=root / "mlp", output_dir=out, device="cpu")
            self.assertEqual([call.kwargs["seed"] for call in train.call_args_list], list(experiment.SEEDS))
            self.assertTrue(all(call.kwargs["epochs"] == 90 and call.kwargs["patience"] == 10 for call in train.call_args_list))
            self.assertTrue(all(call.kwargs["class_weight"] == "balanced" and call.kwargs["hidden_channels"] == 16 for call in train.call_args_list))
            self.assertEqual(len(summary["paired_results"]), 4)
            self.assertTrue(summary["decision"]["graphsage_adds_validation_signal"])
            self.assertFalse(summary["test_labels_parsed"])
            self.assertFalse(summary["test_split_membership_accessed"])
            self.assertTrue((out / "paired_comparison.csv").is_file())
            self.assertTrue((out / "paired_comparison.json").is_file())
            with self.assertRaises(FileExistsError):
                experiment.run(data_root=data, mlp_root=root / "mlp", output_dir=out, device="cpu")

    def test_missing_safe_bundle_input_fails_before_training(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "safe"
            data.mkdir()
            with patch.object(experiment, "load_mlp_results", return_value={seed: {} for seed in experiment.SEEDS}), patch.object(experiment.sage, "run_training") as train:
                with self.assertRaises(FileNotFoundError):
                    experiment.run(data_root=data, mlp_root=root / "mlp", output_dir=root / "out", device="cpu")
            train.assert_not_called()


class MLPManifestContainmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "v3"
        self.root.mkdir()
        self.entries = []
        for name in experiment.V3_EXPECTED_ARTIFACTS:
            path = self.root.joinpath(*name.split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            data = self._payload(name)
            path.write_bytes(data)
            self.entries.append({"filename": name, "archive_member": name, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        self._write_manifest()

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def _payload(name: str) -> bytes:
        flags = {"test_split_membership_accessed": False, "test_labels_parsed": False}
        seed = int(name.split("/")[0].rsplit("seed", 1)[1]) if name.startswith("convergence_90_seed") else 2027
        if name.endswith("reference_metadata.json"):
            value = {"seed": 2027, "split_seed": 2027, "split_assignments_sha256": experiment.SPLIT_SHA, "feature_file_sha256": experiment.FEATURE_SHA, "train_validation_label_sha256": experiment.LABEL_SHA, "feature_names": experiment.FEATURES, "selected_checkpoint_epoch": 90, "selected_validation_metrics": {"pr_auc_average_precision": .7261418027091231, "roc_auc": .9004437157022378, "f1": .7228525121555915, "threshold": .7103161215782166}, **flags}
        elif name.endswith("convergence_summary.json"):
            value = {"experiment": f"amlsim_v2_self_only_mlp_convergence_90_seed{seed}", "seed": seed, "split_seed": 2027, "feature_names": experiment.FEATURES, "selected_checkpoint_epoch": 90, "selected_validation_metrics": {"pr_auc_average_precision": .7, "roc_auc": .89, "f1": .68, "threshold": .7}, **flags}
        elif name.endswith("experiment_config.json"):
            value = {"seed": seed, "preflight": {"split_assignments_sha256": experiment.SPLIT_SHA, "feature_file_sha256": experiment.FEATURE_SHA, "train_validation_label_sha256": experiment.LABEL_SHA}, **flags}
        elif name.endswith("run_config.json"):
            value = {"seed": seed, "feature_names": experiment.FEATURES, "epochs": 90, "epoch_budget_limit": 90, "patience": 10, "dropout": .1, "learning_rate": .001, "weight_decay": .0001, "class_weight": "balanced", "training_positive_weight": 10.090573012939002, **flags}
        elif name.endswith("validation_metrics.json"):
            value = {"selected_epoch": 90, "metrics": {"pr_auc_average_precision": .7, "roc_auc": .89, "f1": .68, "threshold": .7}, "split": flags, **flags}
        elif name.endswith("reproducibility_metadata.json"):
            value = {"seed": seed, **flags}
        else:
            return b"fixture"
        return (json.dumps(value, sort_keys=True) + "\n").encode()

    def _write_manifest(self) -> None:
        value = {"manifest_version": 1, "experiment": "amlsim_v2_self_only_mlp_multiseed_robustness_90", "model_seeds": [42, 123, 2026], "reference_seed": 2027, "split_seed": 2027, "imported_file_count": 18, "aggregate_statistics_recomputed": True, "test_labels_parsed": False, "test_split_membership_accessed": False, "excluded_artifact_classes": ["dataset files", "checkpoints", "prediction files", "unrelated files"], "artifacts": self.entries}
        (self.root / "artifact_manifest.json").write_text(json.dumps(value), encoding="utf-8")

    def _reject_before_artifact_read(self) -> None:
        with patch.object(Path, "read_bytes", side_effect=AssertionError("artifact read before manifest validation")):
            with self.assertRaises(experiment.InputError):
                experiment.load_mlp_results(self.root)

    def test_loads_valid_current_v3_manifest_and_all_four_seed_records(self) -> None:
        results = experiment.load_mlp_results(self.root)
        self.assertEqual(set(results), {42, 123, 2026, 2027})
        self.assertEqual(results[2027]["selected_epoch"], 90)

    def test_unexpected_missing_duplicate_traversal_and_absolute_paths_fail_before_reads(self) -> None:
        mutations = (
            ("unexpected", lambda: self.entries[0].update(filename="new_file.json", archive_member="new_file.json")),
            ("missing", lambda: self.entries.pop()),
            ("duplicate", lambda: self.entries[1].update(filename=self.entries[0]["filename"], archive_member=self.entries[0]["filename"])),
            ("traversal", lambda: self.entries[0].update(filename="../outside.json", archive_member="../outside.json")),
            ("absolute", lambda: self.entries[0].update(filename="C:/outside.json", archive_member="C:/outside.json")),
        )
        original = [dict(item) for item in self.entries]
        for case, mutate in mutations:
            with self.subTest(case=case):
                self.entries = [dict(item) for item in original]
                mutate()
                self._write_manifest()
                self._reject_before_artifact_read()
        self.entries = original

    def _assert_symlink_rejected(self, target: Path) -> None:
        name = experiment.V3_EXPECTED_ARTIFACTS[3]
        path = self.root.joinpath(*name.split("/"))
        original_lstat = Path.lstat

        def fake_lstat(candidate: Path):
            if candidate == path:
                return SimpleNamespace(st_mode=stat.S_IFLNK)
            return original_lstat(candidate)

        # Simulate symlink metadata so these tests run on Windows hosts where
        # creating real symlinks may require privileges. The target argument
        # distinguishes outside-root and inside-root cases; all symlinks reject.
        self.assertTrue(target.is_absolute())
        with patch.object(Path, "lstat", fake_lstat):
            self._reject_before_artifact_read()

    def test_symlink_to_outside_file_is_rejected_before_reads(self) -> None:
        outside = Path(self.temp.name) / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        self._assert_symlink_rejected(outside)

    def test_symlink_inside_report_root_is_also_rejected_before_reads(self) -> None:
        inside = self.root / "aggregated_existing_runs" / "multiseed_summary.json"
        self._assert_symlink_rejected(inside)

    def _assert_real_symlink_rejected(self, target: Path) -> None:
        name = experiment.V3_EXPECTED_ARTIFACTS[3]
        path = self.root.joinpath(*name.split("/"))
        path.unlink()
        try:
            path.symlink_to(target)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"This Windows environment cannot create symlinks: {exc}")
        # Exercise load_mlp_results and prove it rejects the real symlink before
        # opening any artifact listed in the manifest.
        try:
            self._reject_before_artifact_read()
        finally:
            path.unlink(missing_ok=True)

    def test_real_symlink_to_outside_file_is_rejected_before_reads(self) -> None:
        outside = Path(self.temp.name) / "outside-real-link.json"
        outside.write_text("{}", encoding="utf-8")
        self._assert_real_symlink_rejected(outside)

    def test_real_symlink_inside_report_root_is_rejected_before_reads(self) -> None:
        inside = self.root / "aggregated_existing_runs" / "multiseed_summary.json"
        self._assert_real_symlink_rejected(inside)

    def test_size_or_hash_mismatch_fails_after_path_validation(self) -> None:
        original = dict(self.entries[0])
        for field, value in (("size_bytes", original["size_bytes"] + 1), ("sha256", "0" * 64)):
            with self.subTest(field=field):
                self.entries[0] = dict(original)
                self.entries[0][field] = value
                self._write_manifest()
                with self.assertRaisesRegex(experiment.InputError, "hash/size mismatch"):
                    experiment.load_mlp_results(self.root)
        self.entries[0] = original



if __name__ == "__main__":
    unittest.main()
