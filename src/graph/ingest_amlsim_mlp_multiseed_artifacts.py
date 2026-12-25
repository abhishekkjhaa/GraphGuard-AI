"""Validate and import validation-only AMLSim 90-epoch multi-seed artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import stat
import tempfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from statistics import mean, stdev
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "amlsim_v2_self_only_mlp_multiseed_robustness_90"
REFERENCE_EXPERIMENT = "amlsim_v2_self_only_mlp_convergence_90"
ADDITIONAL_SEEDS = (42, 123, 2026)
REFERENCE_SEED = 2027
SPLIT_SEED = 2027
SPLIT_SHA256 = "4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2"
FEATURES_SHA256 = "d88bcd2afee7c46a925f5391f21b8dd97f6d29289a7af06110bf75c0b2e01efd"
TRAIN_VALIDATION_LABELS_SHA256 = "5dc1b7772dcb899ed81cbc7812be506dab699956b8ea419465894ddecd7146c4"
FEATURE_NAMES = (
    "init_balance", "in_tx_count", "out_tx_count", "total_tx_count",
    "in_unique_counterparties", "out_unique_counterparties", "unique_counterparties",
    "in_value_sum", "out_value_sum", "in_value_mean", "out_value_mean", "net_inflow",
    "in_active_step_count", "out_active_step_count", "active_step_count",
    "first_seen_step", "last_seen_step", "reciprocal_counterparties", "self_loop_count",
)
REFERENCE_METRICS = {
    "pr_auc_average_precision": 0.7261418027091231,
    "roc_auc": 0.9004437157022378,
    "f1": 0.7228525121555915,
    "selected_checkpoint_epoch": 90,
    "threshold": 0.7103161215782166,
}
TARGETS = {
    "minimum_validation_pr_auc": 0.6441,
    "maximum_absolute_validation_roc_auc_deterioration": 0.01,
    "minimum_validation_f1": 0.6071,
}
METRICS = ("pr_auc_average_precision", "roc_auc", "f1")
CSV_FIELDS = (
    "seed", "selected_checkpoint_epoch", "threshold",
    "pr_auc_average_precision", "roc_auc", "f1",
)
MAX_MEMBER_SIZE = 32 * 1024 * 1024
MAX_TOTAL_SIZE = 128 * 1024 * 1024


class ArtifactValidationError(ValueError):
    """Raised when the archive is incomplete, inconsistent, or unsafe."""


def expected_artifacts() -> tuple[str, ...]:
    paths = [
        "aggregated_existing_runs/multiseed_summary.json",
        "aggregated_existing_runs/multiseed_summary.csv",
        "aggregated_existing_runs/reference_metadata.json",
    ]
    for seed in ADDITIONAL_SEEDS:
        root = f"convergence_90_seed{seed}"
        paths.extend((
            f"{root}/convergence_summary.json",
            f"{root}/experiment_config.json",
            f"{root}/self_only_mlp/run_config.json",
            f"{root}/self_only_mlp/validation_metrics.json",
            f"{root}/self_only_mlp/reproducibility_metadata.json",
        ))
    return tuple(paths)


def _safe_name(name: str) -> str:
    if not name or "\\" in name or name.startswith("/") or ":" in name:
        raise ArtifactValidationError(f"Unsafe ZIP member path: {name!r}")
    path = PurePosixPath(name)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ArtifactValidationError(f"Unsafe ZIP member path: {name!r}")
    return path.as_posix().rstrip("/")


def _locate(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    expected = set(expected_artifacts())
    found: dict[str, zipfile.ZipInfo] = {}
    wrappers: set[str] = set()
    seen_members: set[str] = set()
    total_size = 0
    for info in archive.infolist():
        name = _safe_name(info.filename)
        if info.is_dir():
            continue
        if name in seen_members:
            raise ArtifactValidationError(f"Duplicate ZIP member: {name}")
        seen_members.add(name)
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ArtifactValidationError(f"Symbolic links are not accepted: {name}")
        if info.flag_bits & 0x1:
            raise ArtifactValidationError(f"Encrypted ZIP member is not accepted: {name}")
        if info.file_size > MAX_MEMBER_SIZE:
            raise ArtifactValidationError(f"ZIP member exceeds size limit: {name}")
        total_size += info.file_size
        if total_size > MAX_TOTAL_SIZE:
            raise ArtifactValidationError("ZIP exceeds total uncompressed size limit")

        matches = [path for path in expected if name == path or name.endswith("/" + path)]
        if not matches:
            raise ArtifactValidationError(f"Unexpected ZIP artifact: {name}")
        # The allowlist is designed so two suffixes cannot match; keep this guard explicit.
        if len(matches) != 1:
            raise ArtifactValidationError(f"Ambiguous ZIP member path: {name}")
        relative = matches[0]
        if relative in found:
            raise ArtifactValidationError(f"Duplicate artifact for {relative}")
        suffix = "/" + relative
        wrappers.add(name[:-len(suffix)] if name.endswith(suffix) else "")
        found[relative] = info

    if len(wrappers) != 1:
        raise ArtifactValidationError("ZIP artifacts must share one common wrapper path")
    missing = sorted(expected - set(found))
    if missing:
        raise ArtifactValidationError("Missing required artifacts: " + ", ".join(missing))
    return found


def _read_bytes(archive: zipfile.ZipFile, info: zipfile.ZipInfo, label: str) -> bytes:
    try:
        # Reading to EOF validates the member's ZIP CRC. Only allowlisted members reach here.
        return archive.read(info)
    except (OSError, zipfile.BadZipFile, RuntimeError, zlib.error) as exc:
        raise ArtifactValidationError(f"Corrupt ZIP artifact: {label}") from exc


def _json(data: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"Invalid JSON in {label}") from exc
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"Expected JSON object in {label}")
    return value


def _csv(data: bytes, label: str, fields: tuple[str, ...]) -> list[dict[str, str]]:
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        if tuple(reader.fieldnames or ()) != fields:
            raise ArtifactValidationError(f"Unexpected CSV columns in {label}")
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ArtifactValidationError(f"Invalid CSV in {label}") from exc
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ArtifactValidationError(f"Empty or malformed CSV in {label}")
    return rows


def _require_false_flags(value: dict[str, Any], label: str) -> None:
    for field in ("test_split_membership_accessed", "test_labels_parsed"):
        if value.get(field) is not False:
            raise ArtifactValidationError(f"{label} must explicitly record {field}=false")


def _close(actual: Any, expected: float, label: str) -> None:
    try:
        value = float(actual)
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(f"Invalid numeric value for {label}") from exc
    if not math.isfinite(value) or not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-10):
        raise ArtifactValidationError(f"Metric mismatch for {label}: {value} != {expected}")


def _seed_metrics(summary: dict[str, Any], val_metrics: dict[str, Any], seed: int) -> dict[str, Any]:
    if summary.get("seed") != seed or summary.get("split_seed") != SPLIT_SEED:
        raise ArtifactValidationError(f"Seed or split seed mismatch for seed {seed}")
    if summary.get("maximum_epochs") != 90 or summary.get("patience") != 10:
        raise ArtifactValidationError(f"Training budget mismatch for seed {seed}")
    if summary.get("feature_names") != list(FEATURE_NAMES):
        raise ArtifactValidationError(f"Feature order mismatch for seed {seed}")
    if summary.get("split_assignments_sha256") != SPLIT_SHA256:
        raise ArtifactValidationError(f"Split hash mismatch for seed {seed}")
    if summary.get("selected_checkpoint_rule") != "lexicographic validation PR-AUC, then ROC-AUC":
        raise ArtifactValidationError(f"Checkpoint-selection rule mismatch for seed {seed}")
    selected_epoch = summary.get("selected_checkpoint_epoch")
    if not isinstance(selected_epoch, int) or not 1 <= selected_epoch <= 90:
        raise ArtifactValidationError(f"Invalid selected checkpoint epoch for seed {seed}")
    if val_metrics.get("selected_epoch") != selected_epoch:
        raise ArtifactValidationError(f"Selected epoch mismatch for seed {seed}")
    metrics = val_metrics.get("metrics")
    summary_metrics = summary.get("selected_validation_metrics")
    if not isinstance(metrics, dict) or not isinstance(summary_metrics, dict):
        raise ArtifactValidationError(f"Missing selected validation metrics for seed {seed}")
    for key in (*METRICS, "threshold"):
        _close(summary_metrics.get(key), float(metrics.get(key, float("nan"))), f"seed {seed} {key}")
    row = {
        "seed": seed,
        "selected_checkpoint_epoch": selected_epoch,
        "threshold": float(metrics["threshold"]),
        **{key: float(metrics[key]) for key in METRICS},
        "targets_met": summary.get("targets_met"),
    }
    if row["targets_met"] != _target_flags(row):
        raise ArtifactValidationError(f"Target attainment mismatch in seed {seed} summary")
    return row


def _validate_run(seed: int, files: dict[str, bytes]) -> dict[str, Any]:
    root = f"convergence_90_seed{seed}"
    summary = _json(files[f"{root}/convergence_summary.json"], f"{root}/convergence_summary.json")
    experiment = _json(files[f"{root}/experiment_config.json"], f"{root}/experiment_config.json")
    run_config = _json(files[f"{root}/self_only_mlp/run_config.json"], f"{root}/self_only_mlp/run_config.json")
    val_metrics = _json(files[f"{root}/self_only_mlp/validation_metrics.json"], f"{root}/self_only_mlp/validation_metrics.json")
    reproducibility = _json(files[f"{root}/self_only_mlp/reproducibility_metadata.json"], f"{root}/self_only_mlp/reproducibility_metadata.json")

    for value, label in (
        (summary, f"seed {seed} convergence summary"),
        (experiment, f"seed {seed} experiment config"),
        (run_config, f"seed {seed} model config"),
        (val_metrics, f"seed {seed} validation metrics"),
        (reproducibility, f"seed {seed} reproducibility metadata"),
    ):
        _require_false_flags(value, label)
    split = val_metrics.get("split")
    if not isinstance(split, dict):
        raise ArtifactValidationError(f"Missing split metadata for seed {seed}")
    _require_false_flags(split, f"seed {seed} validation split metadata")

    if experiment.get("seed") != seed or experiment.get("split_seed") != SPLIT_SEED:
        raise ArtifactValidationError(f"Experiment config seed mismatch for seed {seed}")
    if experiment.get("experiment") != f"amlsim_v2_self_only_mlp_convergence_90_seed{seed}":
        raise ArtifactValidationError(f"Experiment identity mismatch for seed {seed}")
    if run_config.get("seed") != seed or run_config.get("split_seed") != SPLIT_SEED:
        raise ArtifactValidationError(f"Model run config seed mismatch for seed {seed}")
    if run_config.get("split_assignments_sha256") != SPLIT_SHA256:
        raise ArtifactValidationError(f"Model run config split hash mismatch for seed {seed}")
    if run_config.get("feature_names") != list(FEATURE_NAMES) or run_config.get("feature_count") != 19:
        raise ArtifactValidationError(f"Model feature schema mismatch for seed {seed}")
    if run_config.get("epochs") != 90 or run_config.get("epoch_budget_limit") != 90 or run_config.get("patience") != 10:
        raise ArtifactValidationError(f"Model training budget mismatch for seed {seed}")
    if run_config.get("architecture") != "two-hidden-layer self-only MLP; no graph message passing":
        raise ArtifactValidationError(f"Unexpected architecture metadata for seed {seed}")
    fixed_settings = {
        "hidden_channels": 48,
        "dropout": 0.1,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "class_weight": "balanced",
    }
    if any(run_config.get(key) != value for key, value in fixed_settings.items()):
        raise ArtifactValidationError(f"Training configuration mismatch for seed {seed}")
    try:
        training_positive_weight = float(run_config["training_positive_weight"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactValidationError(f"Missing class weight for seed {seed}") from exc
    if not math.isclose(training_positive_weight, 10.090573012939002, rel_tol=1e-9, abs_tol=1e-10):
        raise ArtifactValidationError(f"Class weight mismatch for seed {seed}")
    if split.get("seed") != SPLIT_SEED or split.get("name") != "benchmark_v2_stratified":
        raise ArtifactValidationError(f"Validation split metadata mismatch for seed {seed}")
    preflight = experiment.get("preflight")
    if not isinstance(preflight, dict):
        raise ArtifactValidationError(f"Missing preflight hashes for seed {seed}")
    expected_hashes = {
        "split_assignments_sha256": SPLIT_SHA256,
        "feature_file_sha256": FEATURES_SHA256,
        "train_validation_label_sha256": TRAIN_VALIDATION_LABELS_SHA256,
    }
    for key, expected in expected_hashes.items():
        if preflight.get(key) != expected:
            raise ArtifactValidationError(f"{key} mismatch for seed {seed}")
    if preflight.get("feature_names") != list(FEATURE_NAMES) or preflight.get("split_seed") != SPLIT_SEED:
        raise ArtifactValidationError(f"Preflight schema/split mismatch for seed {seed}")
    if reproducibility.get("seed") != seed or reproducibility.get("split_assignment_sha256") != SPLIT_SHA256:
        raise ArtifactValidationError(f"Reproducibility metadata mismatch for seed {seed}")
    if reproducibility.get("feature_file_sha256") != FEATURES_SHA256:
        raise ArtifactValidationError(f"Feature hash mismatch in reproducibility metadata for seed {seed}")
    if reproducibility.get("training_validation_label_sha256") != TRAIN_VALIDATION_LABELS_SHA256:
        raise ArtifactValidationError(f"Label hash mismatch in reproducibility metadata for seed {seed}")
    if summary.get("experiment") != f"amlsim_v2_self_only_mlp_convergence_90_seed{seed}":
        raise ArtifactValidationError(f"Summary experiment identity mismatch for seed {seed}")
    return _seed_metrics(summary, val_metrics, seed)


def _reference_row(reference: dict[str, Any]) -> dict[str, Any]:
    if reference.get("experiment") != REFERENCE_EXPERIMENT or reference.get("seed") != REFERENCE_SEED:
        raise ArtifactValidationError("Reference experiment identity/seed mismatch")
    if reference.get("split_seed") != SPLIT_SEED or reference.get("feature_names") != list(FEATURE_NAMES):
        raise ArtifactValidationError("Reference split seed or feature order mismatch")
    expected_hashes = {
        "split_assignments_sha256": SPLIT_SHA256,
        "feature_file_sha256": FEATURES_SHA256,
        "train_validation_label_sha256": TRAIN_VALIDATION_LABELS_SHA256,
    }
    for key, expected in expected_hashes.items():
        if reference.get(key) != expected:
            raise ArtifactValidationError(f"Reference {key} mismatch")
    _require_false_flags(reference, "seed-2027 reference metadata")
    metrics = reference.get("selected_validation_metrics")
    if not isinstance(metrics, dict):
        raise ArtifactValidationError("Reference selected metrics are missing")
    for key in (*METRICS, "threshold"):
        _close(metrics.get(key), REFERENCE_METRICS[key], f"reference {key}")
    _close(reference.get("threshold"), REFERENCE_METRICS["threshold"], "reference top-level threshold")
    if reference.get("selected_checkpoint_epoch") != REFERENCE_METRICS["selected_checkpoint_epoch"]:
        raise ArtifactValidationError("Reference selected checkpoint epoch mismatch")
    row = {
        "seed": REFERENCE_SEED,
        "selected_checkpoint_epoch": int(reference["selected_checkpoint_epoch"]),
        "threshold": float(metrics["threshold"]),
        **{key: float(metrics[key]) for key in METRICS},
        "targets_met": reference.get("targets_met"),
    }
    if row["targets_met"] != _target_flags(row):
        raise ArtifactValidationError("Reference target attainment mismatch")
    return row


def _target_flags(row: dict[str, Any]) -> dict[str, bool]:
    roc_deterioration = 0.8699027692457595 - row["roc_auc"]
    return {
        "validation_pr_auc": row["pr_auc_average_precision"] >= TARGETS["minimum_validation_pr_auc"],
        "roc_auc_deterioration": roc_deterioration <= TARGETS["maximum_absolute_validation_roc_auc_deterioration"],
        "validation_f1": row["f1"] >= TARGETS["minimum_validation_f1"],
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_seed = {row["seed"]: row for row in rows}
    if len(by_seed) != 4 or set(by_seed) != {*ADDITIONAL_SEEDS, REFERENCE_SEED}:
        raise ArtifactValidationError("Seed results must contain exactly seeds 42, 123, 2026, and 2027")
    result: dict[str, Any] = {}
    groups = {
        "additional_seeds": ADDITIONAL_SEEDS,
        "all_seeds_including_reference": (*ADDITIONAL_SEEDS, REFERENCE_SEED),
    }
    for group, seeds in groups.items():
        result[group] = {}
        for metric in METRICS:
            values = [float(by_seed[seed][metric]) for seed in seeds]
            result[group][metric] = {
                "mean": mean(values),
                "sample_standard_deviation": stdev(values),
                "minimum": min(values),
                "maximum": max(values),
                "n": len(values),
                "ddof": 1,
            }
    return result


def _validate_aggregate(summary: dict[str, Any], csv_rows: list[dict[str, str]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if summary.get("experiment") != EXPERIMENT or summary.get("additional_seeds") != list(ADDITIONAL_SEEDS) or summary.get("reference_seed") != REFERENCE_SEED:
        raise ArtifactValidationError("Aggregate experiment or seed-group metadata mismatch")
    _require_false_flags(summary, "aggregate summary")
    aggregate = _aggregate(rows)
    supplied_results = summary.get("seed_results")
    if not isinstance(supplied_results, list) or len(supplied_results) != 4:
        raise ArtifactValidationError("Aggregate JSON must contain exactly four seed result rows")
    supplied_by_seed = {row.get("seed"): row for row in supplied_results if isinstance(row, dict)}
    if len(supplied_by_seed) != 4 or set(supplied_by_seed) != {*ADDITIONAL_SEEDS, REFERENCE_SEED}:
        raise ArtifactValidationError("Aggregate JSON contains duplicate, missing, or unexpected seeds")
    for row in rows:
        supplied = supplied_by_seed[row["seed"]]
        for field in ("selected_checkpoint_epoch", "threshold", *METRICS):
            if field == "selected_checkpoint_epoch":
                if supplied.get(field) != row[field]:
                    raise ArtifactValidationError(f"Aggregate JSON mismatch for seed {row['seed']} {field}")
            else:
                _close(supplied.get(field), float(row[field]), f"aggregate JSON seed {row['seed']} {field}")
        if supplied.get("targets_met") != _target_flags(row):
            raise ArtifactValidationError(f"Target attainment mismatch for seed {row['seed']}")

    supplied_aggregate = summary.get("aggregate_statistics")
    if not isinstance(supplied_aggregate, dict) or set(supplied_aggregate) != set(aggregate):
        raise ArtifactValidationError("Aggregate statistics groups mismatch")
    for group, metrics in aggregate.items():
        supplied_group = supplied_aggregate.get(group)
        if not isinstance(supplied_group, dict) or set(supplied_group) != set(metrics):
            raise ArtifactValidationError(f"Aggregate metrics mismatch for group {group}")
        for metric, values in metrics.items():
            supplied_values = supplied_group.get(metric)
            if not isinstance(supplied_values, dict):
                raise ArtifactValidationError(f"Missing aggregate statistic {group}/{metric}")
            for statistic in ("mean", "sample_standard_deviation", "minimum", "maximum"):
                _close(supplied_values.get(statistic), values[statistic], f"{group}/{metric}/{statistic}")
            if supplied_values.get("n") != values["n"] or supplied_values.get("ddof") != 1:
                raise ArtifactValidationError(f"Aggregate sample size/ddof mismatch for {group}/{metric}")

    if len(csv_rows) != 4:
        raise ArtifactValidationError("Aggregate CSV must contain exactly four seed rows")
    csv_by_seed: dict[int, dict[str, str]] = {}
    for row in csv_rows:
        try:
            seed = int(row["seed"])
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError("Invalid seed in aggregate CSV") from exc
        if seed in csv_by_seed:
            raise ArtifactValidationError(f"Duplicate seed {seed} in aggregate CSV")
        csv_by_seed[seed] = row
    if set(csv_by_seed) != {*ADDITIONAL_SEEDS, REFERENCE_SEED}:
        raise ArtifactValidationError("Aggregate CSV has missing or unexpected seeds")
    for row in rows:
        csv_row = csv_by_seed[row["seed"]]
        if int(csv_row["selected_checkpoint_epoch"]) != row["selected_checkpoint_epoch"]:
            raise ArtifactValidationError(f"Aggregate CSV selected epoch mismatch for seed {row['seed']}")
        for field in ("threshold", *METRICS):
            _close(csv_row[field], float(row[field]), f"aggregate CSV seed {row['seed']} {field}")
    return aggregate


def _audit_markdown(rows: list[dict[str, Any]], aggregate: dict[str, Any], manifest_entries: list[dict[str, Any]]) -> str:
    lines = [
        "# AMLSim v2 multi-seed robustness artifact audit",
        "",
        "## Verification",
        "",
        "The importer accepted the allowlisted run metadata after validating each imported member's SHA-256 and ZIP CRC. It cross-checked run summaries, validation metric files, aggregate JSON/CSV, and frozen seed-2027 reference metadata. Aggregate statistics below were recomputed from the three additional selected-checkpoint validation results and the verified reference.",
        "",
        f"- Experiment: `{EXPERIMENT}`; model seeds: 42, 123, 2026; reference seed: 2027.",
        f"- Split seed: {SPLIT_SEED}; split hash: `{SPLIT_SHA256}`.",
        f"- Feature hash: `{FEATURES_SHA256}`; train/validation label digest: `{TRAIN_VALIDATION_LABELS_SHA256}`.",
        "- Feature schema: the exact 19 approved primary AMLSim v2 features, in fixed order.",
        "- Test split membership accessed: false; test labels parsed: false.",
        "- Checkpoints, prediction files, datasets, and unrelated ZIP members were not imported.",
        "",
        "## Selected-checkpoint validation results",
        "",
        "| Seed | Epoch | Threshold | PR-AUC | ROC-AUC | F1 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['seed']} | {row['selected_checkpoint_epoch']} | {row['threshold']:.10f} | {row['pr_auc_average_precision']:.10f} | {row['roc_auc']:.10f} | {row['f1']:.10f} |")
    lines.extend(("", "## Independently recomputed aggregate statistics", ""))
    for group, metrics in aggregate.items():
        lines.extend((f"### {group.replace('_', ' ').title()}", "", "| Metric | Mean | Sample SD (ddof=1) | Min | Max | n |", "|---|---:|---:|---:|---:|---:|"))
        for metric, values in metrics.items():
            lines.append(f"| {metric} | {values['mean']:.10f} | {values['sample_standard_deviation']:.10f} | {values['minimum']:.10f} | {values['maximum']:.10f} | {values['n']} |")
        lines.append("")
    lines.extend((
        "## Limitations",
        "",
        "These are descriptive metrics on one fixed validation split of synthetic AMLSim data with provisional account labels. The seed spread describes training-seed variability on those same validation accounts; it is not a confidence interval, independent generalization estimate, or real-world AML performance claim. No test metrics are reported.",
        "",
        "## Imported-file hashes",
        "",
        "| File | Bytes | SHA-256 |",
        "|---|---:|---|",
    ))
    for entry in manifest_entries:
        lines.append(f"| `{entry['filename']}` | {entry['size_bytes']} | `{entry['sha256']}` |")
    return "\n".join(lines) + "\n"


def ingest_archive(archive_path: Path, output_dir: Path) -> Path:
    """Validate and copy only the declared metadata allowlist into a new report dir."""
    archive_path = Path(archive_path).expanduser().resolve(strict=True)
    output_dir = Path(output_dir).expanduser().resolve()
    reports_root = (PROJECT_ROOT / "reports").resolve()
    if reports_root not in output_dir.parents:
        raise ArtifactValidationError("Output directory must be inside project reports/")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    try:
        archive = zipfile.ZipFile(archive_path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ArtifactValidationError("Input is not a readable ZIP archive") from exc

    with archive:
        found = _locate(archive)
        # Read/hash only required members. Unexpected names have already been rejected,
        # and no test-label or test-membership member is opened or parsed.
        payloads: dict[str, bytes] = {}
        entries: list[dict[str, Any]] = []
        for relative in expected_artifacts():
            info = found[relative]
            data = _read_bytes(archive, info, relative)
            payloads[relative] = data
            entries.append({
                "filename": relative,
                "archive_member": info.filename,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            })
        run_rows = [_validate_run(seed, payloads) for seed in ADDITIONAL_SEEDS]
        reference = _json(payloads["aggregated_existing_runs/reference_metadata.json"], "reference_metadata.json")
        run_rows.append(_reference_row(reference))
        aggregate_json = _json(payloads["aggregated_existing_runs/multiseed_summary.json"], "multiseed_summary.json")
        aggregate_csv = _csv(payloads["aggregated_existing_runs/multiseed_summary.csv"], "multiseed_summary.csv", CSV_FIELDS)
        recomputed = _validate_aggregate(aggregate_json, aggregate_csv, run_rows)

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".amlsim-multiseed-ingest-", dir=output_dir.parent) as temporary:
            staging = Path(temporary) / "ingested"
            staging.mkdir()
            for relative in expected_artifacts():
                destination = staging / Path(*PurePosixPath(relative).parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payloads[relative])
            manifest = {
                "manifest_version": 1,
                "experiment": EXPERIMENT,
                "model_seeds": list(ADDITIONAL_SEEDS),
                "reference_seed": REFERENCE_SEED,
                "split_seed": SPLIT_SEED,
                "imported_file_count": len(entries),
                "artifacts": entries,
                "aggregate_statistics_recomputed": True,
                "test_split_membership_accessed": False,
                "test_labels_parsed": False,
                "excluded_artifact_classes": ["dataset files", "checkpoints", "prediction files", "unrelated files"],
            }
            (staging / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            audit = _audit_markdown(run_rows, recomputed, entries)
            (staging / "post_ingestion_audit.md").write_text(audit, encoding="utf-8", newline="\n")
            if output_dir.exists():
                raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
            os.rename(staging, output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded Kaggle multi-seed ZIP")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "amlsim_mlp_multiseed_robustness_seed2027_ingested")
    args = parser.parse_args()
    destination = ingest_archive(args.archive, args.output_dir)
    print(f"Verified and ingested {len(expected_artifacts())} metadata artifacts into {destination}")
    print(f"Audit: {destination / 'post_ingestion_audit.md'}")


if __name__ == "__main__":
    main()
