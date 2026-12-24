"""Safely ingest validation-only AMLSim MLP/GraphSAGE artifacts from a ZIP.

This module uses only the Python standard library. Checkpoints remain opaque
files: they are hashed and copied, never deserialized or executed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SEED = 2027
MAX_MEMBER_SIZE = 100 * 1024 * 1024
MAX_TOTAL_SIZE = 500 * 1024 * 1024
PREDICTION_COLUMNS = ["nodeid", "isFraud_validation_only", "score", "prediction"]
COMPARISON_COLUMNS = [
    "model", "parameter_count", "selected_epoch", "pr_auc_average_precision",
    "roc_auc", "precision", "recall", "f1", "false_positive_rate", "threshold",
]
EXPECTED_ARTIFACTS = (
    "comparison.json",
    "comparison.csv",
    "self_only_mlp/run_config.json",
    "self_only_mlp/training_log.jsonl",
    "self_only_mlp/validation_metrics.json",
    "self_only_mlp/validation_predictions.csv",
    "self_only_mlp/best_checkpoint.pt",
    "graphsage/run_config.json",
    "graphsage/training_log.jsonl",
    "graphsage/validation_metrics.json",
    "graphsage/validation_predictions.csv",
    "graphsage/best_checkpoint.pt",
)
MODEL_NAMES = ("self_only_mlp", "graphsage")


class ArtifactValidationError(ValueError):
    """Raised when an archive is incomplete, unsafe, or from another experiment."""


def _safe_member_name(name: str) -> str:
    if not name or "\\" in name or name.startswith("/") or ":" in name:
        raise ArtifactValidationError(f"Unsafe ZIP member path: {name!r}")
    path = PurePosixPath(name)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ArtifactValidationError(f"Unsafe ZIP member path: {name!r}")
    return path.as_posix().rstrip("/")


def _find_artifacts(archive: zipfile.ZipFile) -> tuple[dict[str, zipfile.ZipInfo], int]:
    found: dict[str, zipfile.ZipInfo] = {}
    total_size = 0
    seen: set[str] = set()
    for info in archive.infolist():
        normalized = _safe_member_name(info.filename)
        if info.is_dir():
            continue
        if normalized in seen:
            raise ArtifactValidationError(f"Duplicate ZIP member path: {normalized}")
        seen.add(normalized)
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ArtifactValidationError(f"Symbolic links are not accepted: {normalized}")
        if info.flag_bits & 0x1:
            raise ArtifactValidationError(f"Encrypted ZIP members are not accepted: {normalized}")
        if info.file_size > MAX_MEMBER_SIZE:
            raise ArtifactValidationError(f"ZIP member exceeds size limit: {normalized}")
        total_size += info.file_size
        if total_size > MAX_TOTAL_SIZE:
            raise ArtifactValidationError("ZIP exceeds the total uncompressed size limit")

        # Kaggle may wrap the output directory in one or more parent folders.
        # Match only the exact script-produced relative artifact suffixes.
        for expected in EXPECTED_ARTIFACTS:
            if normalized == expected or normalized.endswith("/" + expected):
                if expected in found:
                    raise ArtifactValidationError(f"Multiple ZIP members match {expected}")
                found[expected] = info
                break

    missing = sorted(set(EXPECTED_ARTIFACTS) - set(found))
    if missing:
        raise ArtifactValidationError("Missing required artifacts: " + ", ".join(missing))
    return found, total_size


def _read_json(archive: zipfile.ZipFile, info: zipfile.ZipInfo, label: str) -> dict[str, Any]:
    try:
        value = json.loads(archive.read(info))
    except (UnicodeDecodeError, json.JSONDecodeError, OSError, zipfile.BadZipFile) as exc:
        raise ArtifactValidationError(f"Invalid JSON in {label}") from exc
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"Expected a JSON object in {label}")
    return value


def _read_csv(archive: zipfile.ZipFile, info: zipfile.ZipInfo, label: str) -> list[dict[str, str]]:
    try:
        with archive.open(info) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ArtifactValidationError(f"Missing CSV header in {label}")
            return list(reader)
    except (UnicodeDecodeError, csv.Error, OSError, zipfile.BadZipFile) as exc:
        raise ArtifactValidationError(f"Invalid CSV in {label}") from exc


def _validate_prediction_rows(rows: list[dict[str, str]], label: str) -> tuple[list[str], list[int]]:
    if not rows:
        raise ArtifactValidationError(f"No validation predictions in {label}")
    if list(rows[0]) != PREDICTION_COLUMNS:
        raise ArtifactValidationError(f"Unexpected prediction columns in {label}")
    ids: list[str] = []
    labels: list[int] = []
    for row_number, row in enumerate(rows, start=2):
        node_id = row["nodeid"].strip()
        if not node_id or node_id in ids:
            raise ArtifactValidationError(f"Empty or duplicate validation node ID in {label} row {row_number}")
        try:
            target = int(row["isFraud_validation_only"])
            score = float(row["score"])
            prediction = int(row["prediction"])
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError(f"Invalid prediction values in {label} row {row_number}") from exc
        if target not in (0, 1) or prediction not in (0, 1) or not 0 <= score <= 1:
            raise ArtifactValidationError(f"Out-of-range validation prediction in {label} row {row_number}")
        ids.append(node_id)
        labels.append(target)
    return ids, labels


def _validate_log(rows: list[str], label: str) -> None:
    if not rows:
        raise ArtifactValidationError(f"Empty training log: {label}")
    last_epoch = 0
    for line_number, line in enumerate(rows, start=1):
        try:
            record = json.loads(line)
            epoch = int(record["epoch"])
            loss = float(record["train_loss"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ArtifactValidationError(f"Invalid training log row {line_number}: {label}") from exc
        if epoch <= last_epoch or loss < 0:
            raise ArtifactValidationError(f"Non-monotonic epoch or invalid loss in {label}")
        last_epoch = epoch


def _validate_archive(archive: zipfile.ZipFile, expected_seed: int) -> dict[str, zipfile.ZipInfo]:
    found, _ = _find_artifacts(archive)
    comparison = _read_json(archive, found["comparison.json"], "comparison.json")
    if comparison.get("experiment") != "amlsim_v2_self_only_mlp_vs_directional_graphsage":
        raise ArtifactValidationError("ZIP is not the expected AMLSim MLP vs GraphSAGE experiment")
    shared = comparison.get("shared_settings")
    if not isinstance(shared, dict) or shared.get("seed") != expected_seed:
        raise ArtifactValidationError(f"Experiment seed does not match expected seed {expected_seed}")

    comparison_rows = _read_csv(archive, found["comparison.csv"], "comparison.csv")
    if not comparison_rows or list(comparison_rows[0]) != COMPARISON_COLUMNS:
        raise ArtifactValidationError("Unexpected comparison.csv schema")
    if {row.get("model") for row in comparison_rows} != set(MODEL_NAMES) or len(comparison_rows) != 2:
        raise ArtifactValidationError("Comparison rows must contain exactly the MLP and GraphSAGE models")
    json_model_names = {row.get("model") for row in comparison.get("results", []) if isinstance(row, dict)}
    if json_model_names != set(MODEL_NAMES):
        raise ArtifactValidationError("comparison.json does not contain both expected model names")

    prediction_ids: list[str] | None = None
    prediction_labels: list[int] | None = None
    for model in MODEL_NAMES:
        config = _read_json(archive, found[f"{model}/run_config.json"], f"{model}/run_config.json")
        if config.get("seed") != expected_seed:
            raise ArtifactValidationError(f"Seed mismatch in {model}/run_config.json")
        architecture = str(config.get("architecture", "")).lower()
        if model == "self_only_mlp" and "mlp" not in architecture:
            raise ArtifactValidationError("self_only_mlp run config has an unexpected architecture")
        if model == "graphsage" and "graphsage" not in architecture:
            raise ArtifactValidationError("graphsage run config has an unexpected architecture")

        metrics = _read_json(archive, found[f"{model}/validation_metrics.json"], f"{model}/validation_metrics.json")
        if not isinstance(metrics.get("metrics"), dict) or not isinstance(metrics.get("selected_epoch"), int):
            raise ArtifactValidationError(f"Invalid validation metrics structure for {model}")
        if metrics["selected_epoch"] < 1:
            raise ArtifactValidationError(f"Invalid selected epoch for {model}")

        prediction_rows = _read_csv(archive, found[f"{model}/validation_predictions.csv"], f"{model}/validation_predictions.csv")
        ids, labels = _validate_prediction_rows(prediction_rows, f"{model}/validation_predictions.csv")
        if prediction_ids is None:
            prediction_ids, prediction_labels = ids, labels
        elif ids != prediction_ids or labels != prediction_labels:
            raise ArtifactValidationError("MLP and GraphSAGE validation rows/labels do not align exactly")

        log_bytes = archive.read(found[f"{model}/training_log.jsonl"])
        try:
            log_lines = log_bytes.decode("utf-8").splitlines()
        except UnicodeDecodeError as exc:
            raise ArtifactValidationError(f"Training log is not UTF-8 for {model}") from exc
        _validate_log(log_lines, f"{model}/training_log.jsonl")

    return found


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_archive(archive_path: Path, output_dir: Path, expected_seed: int = EXPECTED_SEED) -> Path:
    """Validate the archive, then extract only allowlisted artifacts to a new directory."""
    archive_path = archive_path.expanduser().resolve(strict=True)
    output_dir = output_dir.expanduser().resolve()
    permitted_roots = (PROJECT_ROOT / "reports", PROJECT_ROOT / "models")
    if not any(output_dir.parent == root.resolve() or root.resolve() in output_dir.parents for root in permitted_roots):
        raise ArtifactValidationError("Output directory must be inside the project reports/ or models/ directory")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact directory: {output_dir}")
    if expected_seed < 0:
        raise ArtifactValidationError("Expected seed must be non-negative")

    try:
        archive = zipfile.ZipFile(archive_path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ArtifactValidationError("Input is not a readable ZIP archive") from exc
    with archive:
        found = _validate_archive(archive, expected_seed)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".amlsim-ingest-", dir=output_dir.parent) as temporary:
            staging = Path(temporary) / "artifacts"
            staging.mkdir()
            manifest_entries = []
            for relative_name in EXPECTED_ARTIFACTS:
                info = found[relative_name]
                destination = staging / Path(*PurePosixPath(relative_name).parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.open(info, "r") as source, destination.open("xb") as target:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        target.write(chunk)
                        digest.update(chunk)
                manifest_entries.append({
                    "filename": relative_name,
                    "archive_member": info.filename,
                    "size_bytes": destination.stat().st_size,
                    "sha256": digest.hexdigest(),
                })
            manifest = {
                "manifest_version": 1,
                "experiment": "amlsim_v2_self_only_mlp_vs_directional_graphsage",
                "expected_seed": expected_seed,
                "source_archive_filename": archive_path.name,
                "source_archive_size_bytes": archive_path.stat().st_size,
                "source_archive_sha256": _sha256_file(archive_path),
                "extracted_artifact_count": len(manifest_entries),
                "artifacts": manifest_entries,
                "checkpoint_handling": "opaque bytes only; not loaded or executed",
                "test_artifacts_extracted": False,
            }
            (staging / "artifact_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            if output_dir.exists():
                raise FileExistsError(f"Refusing to overwrite existing artifact directory: {output_dir}")
            os.rename(staging, output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded Kaggle experiment ZIP")
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "reports" / "amlsim_self_vs_graphsage_seed2027_ingested",
        help="New destination inside project reports/ or models/ (must not already exist)",
    )
    parser.add_argument("--expected-seed", type=int, default=EXPECTED_SEED)
    args = parser.parse_args()
    destination = ingest_archive(args.archive, args.output_dir, args.expected_seed)
    print(f"Validated and safely ingested {len(EXPECTED_ARTIFACTS)} artifacts into {destination}")
    print(f"Manifest: {destination / 'artifact_manifest.json'}")


if __name__ == "__main__":
    main()
