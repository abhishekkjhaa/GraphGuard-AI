from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.graph import run_amlsim_mlp_multiseed_robustness as experiment


def _row(seed: int, ap: float, roc: float, f1: float) -> dict:
    return {
        "seed": seed,
        "selected_checkpoint_epoch": 90,
        "threshold": 0.7,
        "pr_auc_average_precision": ap,
        "roc_auc": roc,
        "f1": f1,
        "targets_met": {},
    }


class MultiSeedAggregationTests(unittest.TestCase):
    def test_sample_statistics_use_new_and_all_seed_groups(self) -> None:
        rows = [_row(42, 0.60, 0.86, 0.55), _row(123, 0.70, 0.88, 0.60),
                _row(2026, 0.80, 0.90, 0.65), _row(2027, 0.6134264206197827,
                                                          0.8699027692457595, 0.5894134477825465)]
        result = experiment.aggregate_seed_rows(rows)
        additional = result["additional_seeds"]["pr_auc_average_precision"]
        self.assertEqual(additional["n"], 3)
        self.assertEqual(additional["ddof"], 1)
        self.assertAlmostEqual(additional["mean"], 0.7)
        self.assertAlmostEqual(additional["minimum"], 0.6)
        self.assertAlmostEqual(additional["maximum"], 0.8)
        self.assertAlmostEqual(additional["sample_standard_deviation"], 0.1)
        all_stats = result["all_seeds_including_reference"]["f1"]
        self.assertEqual(all_stats["n"], 4)
        self.assertAlmostEqual(all_stats["mean"], sum(row["f1"] for row in rows) / 4)

    def test_aggregation_rejects_wrong_seed_membership_and_nonfinite_values(self) -> None:
        rows = [_row(seed, 0.6, 0.8, 0.5) for seed in (42, 123, 2026, 2027)]
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            experiment.aggregate_seed_rows([*rows, _row(999, 0.7, 0.8, 0.5)])
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            experiment.aggregate_seed_rows(rows[:-1])
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            experiment.aggregate_seed_rows([*rows, rows[0]])
        rows[0]["roc_auc"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            experiment.aggregate_seed_rows(rows)

    def test_orchestrator_uses_isolated_seed_paths_and_refuses_existing_root(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "runs"

            def fake_run(*, data_root, output_dir, device_name, seed):
                output_dir.mkdir(parents=True)
                metrics = {
                    "pr_auc_average_precision": 0.6 + seed / 100000,
                    "roc_auc": 0.86 + seed / 100000,
                    "f1": 0.55 + seed / 100000,
                    "threshold": 0.7,
                }
                return {"summary": {
                    "selected_validation_metrics": metrics,
                    "selected_checkpoint_epoch": 90,
                }}

            with patch.object(experiment, "run_mlp_convergence_90", side_effect=fake_run):
                result = experiment.run_multiseed_robustness(output_root=root, device_name="cpu")
            self.assertEqual(
                [row["seed"] for row in result["seed_results"]],
                [42, 123, 2026, 2027],
            )
            reference = result["seed_results"][-1]
            self.assertEqual(reference["selected_checkpoint_epoch"], 90)
            self.assertAlmostEqual(reference["pr_auc_average_precision"], 0.7261418027091231)
            self.assertAlmostEqual(reference["roc_auc"], 0.9004437157022378)
            self.assertAlmostEqual(reference["f1"], 0.7228525121555915)
            self.assertAlmostEqual(reference["threshold"], 0.7103161215782166)
            self.assertEqual(
                reference["targets_met"],
                {
                    "validation_pr_auc": True,
                    "roc_auc_deterioration": True,
                    "validation_f1": True,
                },
            )
            self.assertEqual(
                result["aggregate_statistics"]["all_seeds_including_reference"]
                ["pr_auc_average_precision"]["n"],
                4,
            )
            for seed in experiment.ADDITIONAL_SEEDS:
                self.assertTrue((root / f"convergence_90_seed{seed}").is_dir())
            self.assertTrue((root / "multiseed_summary.json").is_file())
            self.assertTrue((root / "multiseed_summary.csv").is_file())
            self.assertFalse(result["test_labels_parsed"])
            self.assertFalse(result["test_split_membership_accessed"])
            with self.assertRaises(FileExistsError):
                experiment.run_multiseed_robustness(output_root=root, device_name="cpu")

    def test_failed_seed_run_does_not_write_an_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "partial-runs"

            def fail_on_second_seed(*, data_root, output_dir, device_name, seed):
                if seed == 123:
                    raise RuntimeError("synthetic fixture failure")
                output_dir.mkdir(parents=True)
                return {"summary": {
                    "selected_validation_metrics": {
                        "pr_auc_average_precision": 0.6,
                        "roc_auc": 0.8,
                        "f1": 0.5,
                        "threshold": 0.7,
                    },
                    "selected_checkpoint_epoch": 90,
                }}

            with patch.object(experiment, "run_mlp_convergence_90", side_effect=fail_on_second_seed):
                with self.assertRaisesRegex(RuntimeError, "synthetic fixture failure"):
                    experiment.run_multiseed_robustness(output_root=root, device_name="cpu")
            self.assertTrue((root / "convergence_90_seed42").is_dir())
            self.assertFalse((root / "multiseed_summary.json").exists())
            self.assertFalse((root / "multiseed_summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
