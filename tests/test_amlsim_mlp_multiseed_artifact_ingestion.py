from __future__ import annotations

import csv
import io
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from src.graph import ingest_amlsim_mlp_multiseed_artifacts as ingest


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True) + "\n").encode("utf-8")


def _csv_bytes(fields: tuple[str, ...], rows: list[dict[str, object]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _flags(row: dict[str, object]) -> dict[str, bool]:
    roc_drop = 0.8699027692457595 - float(row["roc_auc"])
    return {
        "validation_pr_auc": float(row["pr_auc_average_precision"]) >= ingest.TARGETS["minimum_validation_pr_auc"],
        "roc_auc_deterioration": roc_drop <= ingest.TARGETS["maximum_absolute_validation_roc_auc_deterioration"],
        "validation_f1": float(row["f1"]) >= ingest.TARGETS["minimum_validation_f1"],
    }


def _fixtures() -> tuple[dict[str, bytes], list[dict[str, object]]]:
    files: dict[str, bytes] = {}
    seed_rows: list[dict[str, object]] = []
    for index, seed in enumerate(ingest.ADDITIONAL_SEEDS):
        root = f"convergence_90_seed{seed}"
        val = {
            "pr_auc_average_precision": 0.66 + index * 0.01,
            "roc_auc": 0.88 + index * 0.005,
            "f1": 0.62 + index * 0.01,
            "threshold": 0.65 + index * 0.01,
        }
        epoch = 79 + index
        row: dict[str, object] = {
            "seed": seed,
            "selected_checkpoint_epoch": epoch,
            "threshold": val["threshold"],
            **{key: val[key] for key in ingest.METRICS},
        }
        row["targets_met"] = _flags(row)
        seed_rows.append(row)
        flags_false = {"test_split_membership_accessed": False, "test_labels_parsed": False}
        preflight = {
            "split_seed": ingest.SPLIT_SEED,
            "split_assignments_sha256": ingest.SPLIT_SHA256,
            "feature_file_sha256": ingest.FEATURES_SHA256,
            "train_validation_label_sha256": ingest.TRAIN_VALIDATION_LABELS_SHA256,
            "feature_names": list(ingest.FEATURE_NAMES),
            **flags_false,
        }
        files[f"{root}/convergence_summary.json"] = _json_bytes({
            "experiment": f"amlsim_v2_self_only_mlp_convergence_90_seed{seed}",
            "seed": seed, "split_seed": ingest.SPLIT_SEED,
            "maximum_epochs": 90, "patience": 10,
            "feature_names": list(ingest.FEATURE_NAMES),
            "split_assignments_sha256": ingest.SPLIT_SHA256,
            "selected_checkpoint_epoch": epoch,
            "selected_checkpoint_rule": "lexicographic validation PR-AUC, then ROC-AUC",
            "selected_validation_metrics": val,
            "targets_met": row["targets_met"],
            **flags_false,
        })
        files[f"{root}/experiment_config.json"] = _json_bytes({
            "experiment": f"amlsim_v2_self_only_mlp_convergence_90_seed{seed}",
            "seed": seed, "split_seed": ingest.SPLIT_SEED,
            "preflight": preflight, **flags_false,
        })
        files[f"{root}/self_only_mlp/run_config.json"] = _json_bytes({
            "seed": seed, "split_seed": ingest.SPLIT_SEED,
            "split_assignments_sha256": ingest.SPLIT_SHA256,
            "feature_count": 19, "feature_names": list(ingest.FEATURE_NAMES),
            "epochs": 90, "epoch_budget_limit": 90, "patience": 10,
            "architecture": "two-hidden-layer self-only MLP; no graph message passing",
            "hidden_channels": 48, "dropout": 0.1, "learning_rate": 1e-3,
            "weight_decay": 1e-4, "class_weight": "balanced",
            "training_positive_weight": 10.090573012939002, **flags_false,
        })
        files[f"{root}/self_only_mlp/validation_metrics.json"] = _json_bytes({
            "selected_epoch": epoch, "metrics": val,
            "split": {"name": "benchmark_v2_stratified", "seed": ingest.SPLIT_SEED, **flags_false},
            **flags_false,
        })
        files[f"{root}/self_only_mlp/reproducibility_metadata.json"] = _json_bytes({
            "seed": seed,
            "split_assignment_sha256": ingest.SPLIT_SHA256,
            "feature_file_sha256": ingest.FEATURES_SHA256,
            "training_validation_label_sha256": ingest.TRAIN_VALIDATION_LABELS_SHA256,
            **flags_false,
        })

    reference = {
        "experiment": ingest.REFERENCE_EXPERIMENT,
        "seed": ingest.REFERENCE_SEED,
        "split_seed": ingest.SPLIT_SEED,
        "split_assignments_sha256": ingest.SPLIT_SHA256,
        "feature_file_sha256": ingest.FEATURES_SHA256,
        "train_validation_label_sha256": ingest.TRAIN_VALIDATION_LABELS_SHA256,
        "feature_names": list(ingest.FEATURE_NAMES),
        "selected_checkpoint_epoch": ingest.REFERENCE_METRICS["selected_checkpoint_epoch"],
        "threshold": ingest.REFERENCE_METRICS["threshold"],
        "selected_validation_metrics": {key: ingest.REFERENCE_METRICS[key] for key in (*ingest.METRICS, "threshold")},
        "targets_met": {
            "validation_pr_auc": True,
            "roc_auc_deterioration": True,
            "validation_f1": True,
        },
        "test_split_membership_accessed": False,
        "test_labels_parsed": False,
    }
    reference_row = {
        "seed": 2027,
        "selected_checkpoint_epoch": reference["selected_checkpoint_epoch"],
        "threshold": reference["threshold"],
        **{key: reference["selected_validation_metrics"][key] for key in ingest.METRICS},
        "targets_met": reference["targets_met"],
    }
    rows = [*seed_rows, reference_row]
    aggregate = ingest._aggregate(rows)
    files["aggregated_existing_runs/reference_metadata.json"] = _json_bytes(reference)
    files["aggregated_existing_runs/multiseed_summary.json"] = _json_bytes({
        "experiment": ingest.EXPERIMENT,
        "additional_seeds": list(ingest.ADDITIONAL_SEEDS),
        "reference_seed": ingest.REFERENCE_SEED,
        "seed_results": rows,
        "aggregate_statistics": aggregate,
        "statistic_definition": "sample standard deviation with ddof=1; descriptive validation variability only",
        "test_split_membership_accessed": False,
        "test_labels_parsed": False,
    })
    files["aggregated_existing_runs/multiseed_summary.csv"] = _csv_bytes(
        ingest.CSV_FIELDS,
        [{field: row[field] for field in ingest.CSV_FIELDS} for row in rows],
    )
    return files, rows


class MultiSeedArtifactIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project = self.root / "project"
        (self.project / "reports").mkdir(parents=True)
        self.archive = self.root / "multiseed.zip"
        self.output = self.project / "reports" / "multiseed_ingested"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_zip(self, files: dict[str, bytes], *, wrapper: str = "kaggle-output") -> None:
        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_STORED) as stream:
            for name, payload in files.items():
                stream.writestr(f"{wrapper}/{name}", payload)

    def ingest(self) -> Path:
        with patch.object(ingest, "PROJECT_ROOT", self.project):
            return ingest.ingest_archive(self.archive, self.output)

    def test_valid_ingestion_hashes_allowlist_and_writes_independent_audit(self) -> None:
        files, rows = _fixtures()
        self.write_zip(files)
        destination = self.ingest()
        manifest = json.loads((destination / "artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["imported_file_count"], len(ingest.expected_artifacts()))
        self.assertFalse(manifest["test_labels_parsed"])
        self.assertFalse(manifest["test_split_membership_accessed"])
        self.assertEqual(len(manifest["artifacts"]), len(ingest.expected_artifacts()))
        for item in manifest["artifacts"]:
            data = (destination / item["filename"]).read_bytes()
            self.assertEqual(len(data), item["size_bytes"])
            self.assertEqual(ingest.hashlib.sha256(data).hexdigest(), item["sha256"])
        self.assertTrue((destination / "post_ingestion_audit.md").is_file())
        self.assertIn("Independently recomputed", (destination / "post_ingestion_audit.md").read_text(encoding="utf-8"))
        self.assertFalse(any(path.suffix in {".pt", ".csv"} and "validation" in path.name for path in destination.rglob("*")))
        self.assertEqual(rows[0]["seed"], 42)

    def test_missing_duplicate_and_unexpected_artifacts_are_rejected(self) -> None:
        files, _ = _fixtures()
        missing = dict(files)
        missing.pop("convergence_90_seed123/self_only_mlp/reproducibility_metadata.json")
        self.write_zip(missing)
        with self.assertRaisesRegex(ingest.ArtifactValidationError, "Missing required"):
            self.ingest()

        duplicate = dict(files)
        duplicate["second-copy/convergence_90_seed42/convergence_summary.json"] = files["convergence_90_seed42/convergence_summary.json"]
        self.write_zip(duplicate)
        with self.assertRaisesRegex(ingest.ArtifactValidationError, "Duplicate artifact"):
            self.ingest()

        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_STORED) as archive:
            for index, (name, payload) in enumerate(files.items()):
                wrapper = "kaggle-output" if index % 2 else "another-wrapper"
                archive.writestr(f"{wrapper}/{name}", payload)
        with self.assertRaisesRegex(ingest.ArtifactValidationError, "common wrapper"):
            self.ingest()

        unexpected = dict(files)
        unexpected["test_labels.csv"] = b"nodeid,isFraud\nnever-open-this,1\n"
        self.write_zip(unexpected)
        with self.assertRaisesRegex(ingest.ArtifactValidationError, "Unexpected ZIP artifact"):
            self.ingest()
        self.assertFalse(self.output.exists())

    def test_corrupt_member_crc_is_rejected(self) -> None:
        files, _ = _fixtures()
        self.write_zip(files)
        member = "kaggle-output/convergence_90_seed42/convergence_summary.json"
        with zipfile.ZipFile(self.archive, "r") as stream:
            info = stream.getinfo(member)
            offset = info.header_offset
        with self.archive.open("r+b") as stream:
            stream.seek(offset + 26)
            name_length, extra_length = struct.unpack("<HH", stream.read(4))
            data_offset = offset + 30 + name_length + extra_length
            stream.seek(data_offset)
            byte = stream.read(1)
            stream.seek(data_offset)
            stream.write(bytes([byte[0] ^ 0x01]))
        with self.assertRaisesRegex(ingest.ArtifactValidationError, "Corrupt ZIP artifact"):
            self.ingest()
        self.assertFalse(self.output.exists())

    def test_aggregate_metric_mismatch_is_rejected(self) -> None:
        files, _ = _fixtures()
        aggregate = json.loads(files["aggregated_existing_runs/multiseed_summary.json"])
        aggregate["aggregate_statistics"]["additional_seeds"]["f1"]["mean"] += 0.02
        files["aggregated_existing_runs/multiseed_summary.json"] = _json_bytes(aggregate)
        self.write_zip(files)
        with self.assertRaisesRegex(ingest.ArtifactValidationError, "Metric mismatch"):
            self.ingest()
        self.assertFalse(self.output.exists())

    def test_run_split_hash_feature_and_epoch_inconsistencies_are_rejected(self) -> None:
        files, _ = _fixtures()
        value = json.loads(files["convergence_90_seed42/experiment_config.json"])
        value["preflight"]["split_assignments_sha256"] = "0" * 64
        files["convergence_90_seed42/experiment_config.json"] = _json_bytes(value)
        self.write_zip(files)
        with self.assertRaisesRegex(ingest.ArtifactValidationError, "split_assignments_sha256 mismatch"):
            self.ingest()


if __name__ == "__main__":
    unittest.main()
