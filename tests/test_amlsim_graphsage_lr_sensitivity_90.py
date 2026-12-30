from __future__ import annotations

import json
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.graph import run_amlsim_graphsage_lr_sensitivity_90 as experiment
from src.graph import run_amlsim_mlp_graphsage_90_comparison as paired


class GraphSAGELearningRateSensitivityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "safe_bundle"
        self.data.mkdir()
        self.reference = self.root / "reference_lr001"
        self.reference.mkdir()
        self.output = self.root / "sensitivity_lr0005"
        self._write_reference()

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def _config(seed: int, learning_rate: float) -> dict[str, object]:
        return {**experiment._expected_run_config(seed, learning_rate), "test_labels_parsed": False}

    def _write_reference(self) -> None:
        rows = []
        for seed in experiment.SEEDS:
            ap = experiment.REFERENCE_PR_AUC[seed]
            epoch = experiment.REFERENCE_SELECTED_EPOCH[seed]
            config = self._config(seed, experiment.REFERENCE_LEARNING_RATE)
            run_dir = self.reference / f"graphsage_seed{seed}"
            run_dir.mkdir()
            (run_dir / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
            (run_dir / "feature_normalization.json").write_text(json.dumps(self._normalization()), encoding="utf-8")
            metrics = {"pr_auc_average_precision": ap, "roc_auc": 0.8 + seed / 100000.0, "f1": 0.5, "threshold": 0.5}
            (run_dir / "validation_metrics.json").write_text(json.dumps({"selected_epoch": epoch, "metrics": metrics, "split": {"test_labels_parsed": False}}), encoding="utf-8")
            reproducibility = {"split_assignment_sha256": paired.SPLIT_SHA, "feature_file_sha256": paired.FEATURE_SHA,
                               "training_validation_label_sha256": paired.LABEL_SHA, "test_labels_parsed": False}
            (run_dir / "reproducibility_metadata.json").write_text(json.dumps(reproducibility), encoding="utf-8")
            rows.append({"seed": seed, "graphsage": {"selected_epoch": epoch, **metrics}})
        summary = {"experiment": "amlsim_v2_self_only_mlp_vs_directional_graphsage_90_seed_paired",
                   "model_seeds": list(experiment.SEEDS), "split_seed": 2027, "epochs_max": 90, "patience": 10,
                   "paired_results": rows, "test_labels_parsed": False, "test_split_membership_accessed": False}
        (self.reference / "paired_comparison.json").write_text(json.dumps(summary), encoding="utf-8")

    @staticmethod
    def _normalization() -> dict[str, object]:
        return {"fit_scope": "training node indices only", "feature_names": paired.FEATURES,
                "mean_by_feature": {name: 0.0 for name in paired.FEATURES},
                "scale_by_feature": {name: 1.0 for name in paired.FEATURES}}

    def _fake_training(self, **kwargs):
        seed = kwargs["seed"]
        output_dir = Path(kwargs["output_dir"])
        output_dir.mkdir(parents=True)
        (output_dir / "feature_normalization.json").write_text(json.dumps(self._normalization()), encoding="utf-8")
        config = self._config(seed, experiment.SENSITIVITY_LEARNING_RATE)
        metrics = {"pr_auc_average_precision": experiment.REFERENCE_PR_AUC[seed] + 0.01,
                   "roc_auc": 0.86, "f1": 0.6, "threshold": 0.5}
        return {"config": config, "selected_epoch": experiment.REFERENCE_SELECTED_EPOCH[seed], "validation_metrics": metrics}

    def test_learning_rate_is_only_changed_config_value(self) -> None:
        reference = experiment._expected_run_config(42, experiment.REFERENCE_LEARNING_RATE)
        sensitivity = experiment._expected_run_config(42, experiment.SENSITIVITY_LEARNING_RATE)
        self.assertEqual({key for key in reference if reference[key] != sensitivity[key]}, {"learning_rate"})
        self.assertEqual(sensitivity["learning_rate"], 0.0005)

    def test_reference_requires_all_four_valid_seeds_and_verified_settings(self) -> None:
        references, hashes = experiment.load_reference_results(self.reference)
        self.assertEqual(set(references), {42, 123, 2026, 2027})
        self.assertEqual(references[2027]["selected_epoch"], 17)
        self.assertIn("graphsage_seed2026/run_config.json", hashes)
        bad_config = self.reference / "graphsage_seed42" / "run_config.json"
        config = json.loads(bad_config.read_text(encoding="utf-8"))
        config["learning_rate"] = 0.0005
        bad_config.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(experiment.ExperimentInputError, "config mismatch"):
            experiment.load_reference_results(self.reference)

    def test_default_reference_directory_matches_completed_kaggle_experiment(self) -> None:
        self.assertEqual(experiment.DEFAULT_REFERENCE_DIR.as_posix(), "/kaggle/working/graphguard_amlsim_mlp_graphsage_90_comparison")

    def test_explicit_reference_dir_cli_argument_is_forwarded(self) -> None:
        explicit_reference = self.root / "explicit-baseline"
        argv = ["runner", "--data-root", str(self.data), "--reference-dir", str(explicit_reference),
                "--output-dir", str(self.output), "--device", "cpu"]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(experiment, "run", return_value={"ok": True}) as run, redirect_stdout(output):
            experiment.main()
        self.assertEqual(run.call_args.kwargs["reference_dir"], explicit_reference)
        self.assertIn('"ok": true', output.getvalue())

    def test_missing_reference_artifact_fails_before_training(self) -> None:
        (self.reference / "graphsage_seed2027" / "validation_metrics.json").unlink()
        with patch.object(experiment.sage, "run_training") as train:
            with self.assertRaises(experiment.ExperimentInputError):
                experiment.run(data_root=self.data, reference_dir=self.reference, output_dir=self.output, device="cuda")
        train.assert_not_called()

    def test_missing_seed_directory_fails_before_training(self) -> None:
        import shutil

        shutil.rmtree(self.reference / "graphsage_seed2026")
        with patch.object(experiment.sage, "run_training") as train:
            with self.assertRaises(experiment.ExperimentInputError):
                experiment.run(data_root=self.data, reference_dir=self.reference, output_dir=self.output, device="cuda")
        train.assert_not_called()

    def test_runs_four_seeds_at_lower_rate_and_writes_paired_aggregates(self) -> None:
        with patch.object(experiment, "_preflight"), patch.object(experiment.sage, "run_training", side_effect=self._fake_training) as train:
            summary = experiment.run(data_root=self.data, reference_dir=self.reference, output_dir=self.output, device="cpu")
        self.assertEqual([call.kwargs["seed"] for call in train.call_args_list], list(experiment.SEEDS))
        self.assertTrue(all(call.kwargs["learning_rate"] == 0.0005 for call in train.call_args_list))
        self.assertTrue(all(call.kwargs["epochs"] == 90 and call.kwargs["patience"] == 10 for call in train.call_args_list))
        self.assertTrue(all(call.kwargs["labels_path"] == self.data / "train_validation_labels.csv" for call in train.call_args_list))
        self.assertTrue(all("test" not in {key.lower() for key in call.kwargs} for call in train.call_args_list))
        self.assertAlmostEqual(summary["mean_delta_pr_auc"], 0.01)
        self.assertEqual([call.kwargs["output_dir"].name for call in train.call_args_list], [f"graphsage_seed{seed}" for seed in experiment.SEEDS])
        self.assertEqual(summary["split_seed"], 2027)
        saved_config = json.loads((self.output / "experiment_config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_config["feature_names"], paired.FEATURES)
        self.assertEqual(saved_config["split_assignments_sha256"], paired.SPLIT_SHA)
        self.assertEqual(saved_config["feature_file_sha256"], paired.FEATURE_SHA)
        self.assertEqual(saved_config["train_validation_label_sha256"], paired.LABEL_SHA)
        self.assertFalse(summary["test_labels_parsed"])
        self.assertFalse(summary["test_split_membership_accessed"])
        self.assertTrue((self.output / "experiment_config.json").is_file())
        self.assertTrue((self.output / "learning_rate_sensitivity_summary.json").is_file())
        self.assertTrue((self.output / "learning_rate_sensitivity_summary.csv").is_file())
        with self.assertRaises(FileExistsError):
            experiment.run(data_root=self.data, reference_dir=self.reference, output_dir=self.output, device="cpu")

    def test_invalid_reference_seed_set_is_rejected(self) -> None:
        path = self.reference / "paired_comparison.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["model_seeds"] = [42, 123, 2026]
        path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaises(experiment.ExperimentInputError):
            experiment.load_reference_results(self.reference)

    def test_output_cannot_overlap_reference_directory(self) -> None:
        with self.assertRaises(experiment.ExperimentInputError):
            experiment.run(data_root=self.data, reference_dir=self.reference, output_dir=self.reference / "child", device="cpu")

    def test_failed_safe_bundle_preflight_stops_before_training(self) -> None:
        with patch.object(experiment, "_preflight", side_effect=experiment.ExperimentInputError("hash mismatch")), patch.object(experiment.sage, "run_training") as train:
            with self.assertRaisesRegex(experiment.ExperimentInputError, "hash mismatch"):
                experiment.run(data_root=self.data, reference_dir=self.reference, output_dir=self.output, device="cpu")
        train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
