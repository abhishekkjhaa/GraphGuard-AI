from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.graph.ingest_amlsim_comparison_artifacts import (
    COMPARISON_COLUMNS,
    EXPECTED_ARTIFACTS,
    PREDICTION_COLUMNS,
    ArtifactValidationError,
    ingest_archive,
)


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def _csv_bytes(columns: list[str], rows: list[list[object]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue().encode()


def _valid_members() -> dict[str, bytes]:
    seed = 2027
    result_rows = [
        {"model": "self_only_mlp", "parameter_count": 3361, "selected_epoch": 2,
         "pr_auc_average_precision": 0.3, "roc_auc": 0.5, "precision": 0.2,
         "recall": 0.4, "f1": 0.27, "false_positive_rate": 0.1, "threshold": 0.5},
        {"model": "graphsage", "parameter_count": 3377, "selected_epoch": 2,
         "pr_auc_average_precision": 0.32, "roc_auc": 0.51, "precision": 0.2,
         "recall": 0.4, "f1": 0.27, "false_positive_rate": 0.1, "threshold": 0.5},
    ]
    members = {
        "comparison.json": _json_bytes({
            "experiment": "amlsim_v2_self_only_mlp_vs_directional_graphsage",
            "shared_settings": {"seed": seed}, "results": result_rows,
        }),
        "comparison.csv": _csv_bytes(COMPARISON_COLUMNS, [[row[c] for c in COMPARISON_COLUMNS] for row in result_rows]),
    }
    for model, architecture in (("self_only_mlp", "two-hidden-layer self-only MLP"),
                                ("graphsage", "two-layer directional mean GraphSAGE")):
        prefix = model + "/"
        members[prefix + "run_config.json"] = _json_bytes({"seed": seed, "architecture": architecture})
        members[prefix + "training_log.jsonl"] = b'{"epoch": 1, "train_loss": 0.8}\n{"epoch": 2, "train_loss": 0.7}\n'
        members[prefix + "validation_metrics.json"] = _json_bytes({"selected_epoch": 2, "metrics": {"pr_auc_average_precision": 0.3}})
        members[prefix + "validation_predictions.csv"] = _csv_bytes(
            PREDICTION_COLUMNS, [["node-1", 0, 0.2, 0], ["node-2", 1, 0.8, 1]]
        )
        # Opaque sentinel bytes prove that the importer does not deserialize checkpoints.
        members[prefix + "best_checkpoint.pt"] = b"opaque checkpoint payload"
    return members


class ArtifactIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report_temp = tempfile.TemporaryDirectory(
            prefix=".test-amlsim-ingest-", dir=Path(__file__).resolve().parents[1] / "reports"
        )
        self.root = Path(self.report_temp.name)
        self.archive = self.root / "kaggle-output.zip"
        self.output = self.root / "ingested"

    def tearDown(self) -> None:
        self.report_temp.cleanup()

    def write_zip(self, additions: dict[str, bytes] | None = None, wrapper: bool = True) -> None:
        members = _valid_members()
        if additions:
            members.update(additions)
        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_DEFLATED) as stream:
            for name, content in members.items():
                archive_name = "download-wrapper/experiment-output/" + name if wrapper else name
                stream.writestr(archive_name, content)

    def test_accepts_exact_runner_output_tree_at_zip_root(self) -> None:
        self.write_zip(wrapper=False)
        destination = ingest_archive(self.archive, self.output)
        self.assertTrue((destination / "comparison.json").is_file())
        self.assertTrue((destination / "self_only_mlp" / "best_checkpoint.pt").is_file())
        self.assertTrue((destination / "graphsage" / "validation_predictions.csv").is_file())

    def test_extracts_only_allowlisted_artifacts_and_writes_hash_manifest(self) -> None:
        self.write_zip({
            "test_labels.csv": b"nodeid,isFraud\nsecret-test-node,1\n",
            "test_predictions.csv": b"test score\n",
            "unrelated/not-needed.txt": b"ignore me",
        })
        destination = ingest_archive(self.archive, self.output)
        extracted = {
            path.relative_to(destination).as_posix()
            for path in destination.rglob("*") if path.is_file() and path.name != "artifact_manifest.json"
        }
        self.assertEqual(extracted, set(EXPECTED_ARTIFACTS))
        self.assertFalse(any("test" in name.lower() for name in extracted))
        manifest = json.loads((destination / "artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["extracted_artifact_count"], len(EXPECTED_ARTIFACTS))
        self.assertEqual(len(manifest["artifacts"]), len(EXPECTED_ARTIFACTS))
        self.assertTrue(all(len(item["sha256"]) == 64 and item["size_bytes"] >= 0 for item in manifest["artifacts"]))

    def test_missing_required_file_fails_before_creating_output(self) -> None:
        members = _valid_members()
        del members["graphsage/best_checkpoint.pt"]
        with zipfile.ZipFile(self.archive, "w") as stream:
            for name, content in members.items():
                stream.writestr(name, content)
        with self.assertRaisesRegex(ArtifactValidationError, "Missing required artifacts"):
            ingest_archive(self.archive, self.output)
        self.assertFalse(self.output.exists())

    def test_seed_mismatch_is_rejected(self) -> None:
        members = _valid_members()
        members["self_only_mlp/run_config.json"] = _json_bytes({"seed": 7, "architecture": "MLP"})
        with zipfile.ZipFile(self.archive, "w") as stream:
            for name, content in members.items():
                stream.writestr(name, content)
        with self.assertRaisesRegex(ArtifactValidationError, "Seed mismatch"):
            ingest_archive(self.archive, self.output)
        self.assertFalse(self.output.exists())

    def test_unsafe_path_is_rejected_even_when_not_allowlisted(self) -> None:
        self.write_zip({"../../escape.txt": b"no"})
        with self.assertRaisesRegex(ArtifactValidationError, "Unsafe ZIP member path"):
            ingest_archive(self.archive, self.output)
        self.assertFalse((self.root.parent / "escape.txt").exists())

    def test_existing_destination_is_never_overwritten(self) -> None:
        self.write_zip()
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            ingest_archive(self.archive, self.output)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
