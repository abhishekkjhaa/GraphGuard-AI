"""Pair audited 90-epoch MLP results with same-seed GraphSAGE validation runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from statistics import mean
from typing import Any

from src.graph import train_amlsim_graphsage as sage

SEEDS = (42, 123, 2026, 2027)
FEATURES = ["init_balance", "in_tx_count", "out_tx_count", "total_tx_count", "in_unique_counterparties", "out_unique_counterparties", "unique_counterparties", "in_value_sum", "out_value_sum", "in_value_mean", "out_value_mean", "net_inflow", "in_active_step_count", "out_active_step_count", "active_step_count", "first_seen_step", "last_seen_step", "reciprocal_counterparties", "self_loop_count"]
SPLIT_SHA = "4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2"
FEATURE_SHA = "d88bcd2afee7c46a925f5391f21b8dd97f6d29289a7af06110bf75c0b2e01efd"
LABEL_SHA = "5dc1b7772dcb899ed81cbc7812be506dab699956b8ea419465894ddecd7146c4"
MLP_DEFAULT = Path("reports/amlsim_mlp_multiseed_robustness_seed2027_ingested_v3")
DATA_DEFAULT = Path("/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe")
OUTPUT_DEFAULT = Path("/kaggle/working/graphguard_amlsim_v2_mlp_vs_graphsage_90_seed_paired")
V3_EXPECTED_ARTIFACTS = (
    "aggregated_existing_runs/multiseed_summary.json",
    "aggregated_existing_runs/multiseed_summary.csv",
    "aggregated_existing_runs/reference_metadata.json",
    "convergence_90_seed42/convergence_summary.json",
    "convergence_90_seed42/experiment_config.json",
    "convergence_90_seed42/self_only_mlp/run_config.json",
    "convergence_90_seed42/self_only_mlp/validation_metrics.json",
    "convergence_90_seed42/self_only_mlp/reproducibility_metadata.json",
    "convergence_90_seed123/convergence_summary.json",
    "convergence_90_seed123/experiment_config.json",
    "convergence_90_seed123/self_only_mlp/run_config.json",
    "convergence_90_seed123/self_only_mlp/validation_metrics.json",
    "convergence_90_seed123/self_only_mlp/reproducibility_metadata.json",
    "convergence_90_seed2026/convergence_summary.json",
    "convergence_90_seed2026/experiment_config.json",
    "convergence_90_seed2026/self_only_mlp/run_config.json",
    "convergence_90_seed2026/self_only_mlp/validation_metrics.json",
    "convergence_90_seed2026/self_only_mlp/reproducibility_metadata.json",
)


class InputError(ValueError):
    pass


def _validated_manifest_paths(root: Path, manifest: dict[str, Any]) -> dict[str, tuple[Path, int, str]]:
    """Validate the entire manifest and every target path without opening artifacts."""
    root = Path(root).resolve(strict=True)
    expected = set(V3_EXPECTED_ARTIFACTS)
    manifest_keys = {"manifest_version", "experiment", "model_seeds", "reference_seed", "split_seed", "imported_file_count", "artifacts", "aggregate_statistics_recomputed", "test_split_membership_accessed", "test_labels_parsed", "excluded_artifact_classes"}
    if set(manifest) != manifest_keys:
        raise InputError("MLP artifact manifest has missing or unexpected top-level fields")
    if (manifest.get("manifest_version") != 1 or
            manifest.get("experiment") != "amlsim_v2_self_only_mlp_multiseed_robustness_90" or
            manifest.get("model_seeds") != [42, 123, 2026] or
            manifest.get("reference_seed") != 2027 or manifest.get("split_seed") != 2027 or
            manifest.get("imported_file_count") != len(expected) or
            manifest.get("aggregate_statistics_recomputed") is not True or
            manifest.get("test_labels_parsed") is not False or
            manifest.get("test_split_membership_accessed") is not False or
            manifest.get("excluded_artifact_classes") != ["dataset files", "checkpoints", "prediction files", "unrelated files"]):
        raise InputError("MLP artifact manifest metadata is inconsistent with the audited v3 report")
    entries = manifest.get("artifacts")
    if not isinstance(entries, list) or len(entries) != len(expected):
        raise InputError("MLP artifact manifest must contain exactly 18 entries")
    found: dict[str, tuple[Path, int, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"filename", "archive_member", "size_bytes", "sha256"}:
            raise InputError("Malformed MLP artifact manifest entry")
        name, archive_member = entry["filename"], entry["archive_member"]
        if not isinstance(name, str) or not isinstance(archive_member, str):
            raise InputError("Artifact filenames must be strings")
        if (not name or "\\" in name or "\x00" in name or ":" in name or
                name.startswith("/") or name.startswith("\\") or
                PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute() or
                PureWindowsPath(name).drive or any(part in {"", ".", ".."} for part in name.split("/"))):
            raise InputError(f"Unsafe or non-relative MLP artifact path: {name!r}")
        if name not in expected:
            raise InputError(f"Unexpected MLP artifact filename: {name}")
        if name in found:
            raise InputError(f"Duplicate MLP artifact filename: {name}")
        size, digest = entry["size_bytes"], entry["sha256"]
        if type(size) is not int or size < 0 or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise InputError(f"Invalid size or SHA-256 metadata for {name}")
        # v3 exports use the exact relative path as the ZIP source member.
        if archive_member != name:
            raise InputError(f"Unexpected archive source path for {name}")

        candidate = root.joinpath(*name.split("/"))
        current = root
        for component in name.split("/"):
            current = current / component
            try:
                mode = current.lstat().st_mode
            except OSError as exc:
                raise InputError(f"Missing MLP artifact path: {name}") from exc
            if stat.S_ISLNK(mode):
                raise InputError(f"Symlink in MLP artifact path is not accepted: {name}")
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise InputError(f"Cannot resolve MLP artifact path: {name}") from exc
        if root not in resolved.parents or not stat.S_ISREG(resolved.stat().st_mode):
            raise InputError(f"MLP artifact path escapes report root or is not a regular file: {name}")
        found[name] = (resolved, size, digest)
    if set(found) != expected:
        missing = sorted(expected - set(found))
        raise InputError("MLP artifact manifest is missing expected files: " + ", ".join(missing))
    return found


def _preflight_safe_bundle(data_root: Path) -> None:
    train, validation, seed, digest = sage.load_allowed_split_ids(data_root / "split_manifest_kaggle.json")
    if seed != 2027 or digest != SPLIT_SHA:
        raise InputError("Safe-bundle split does not match the fixed 2027 manifest")
    _, names, _ = sage.load_primary_features(data_root / "feature_schema_v2.json", data_root / "primary_account_features_v2.csv")
    if names != FEATURES or hashlib.sha256((data_root / "primary_account_features_v2.csv").read_bytes()).hexdigest() != FEATURE_SHA:
        raise InputError("Safe-bundle feature order/hash mismatch")
    train_labels, validation_labels = sage.load_train_validation_labels(data_root / "train_validation_labels.csv", train, validation)
    if sage.sha256_json({"train": train_labels, "validation": validation_labels}) != LABEL_SHA:
        raise InputError("Safe-bundle train/validation label digest mismatch")


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise InputError(f"Expected JSON object: {path}")
    return value


def load_mlp_results(root: Path) -> dict[int, dict[str, Any]]:
    root = Path(root).resolve(strict=True)
    manifest = _json(root / "artifact_manifest.json")
    # Validate all manifest fields and all paths before opening any listed file.
    artifact_paths = _validated_manifest_paths(root, manifest)
    for name, (path, expected_size, expected_hash) in artifact_paths.items():
        if path.stat().st_size != expected_size or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise InputError(f"MLP artifact hash/size mismatch: {name}")
    result = {}
    for seed in SEEDS[:3]:
        base = root / f"convergence_90_seed{seed}"
        summary = _json(base / "convergence_summary.json")
        config = _json(base / "experiment_config.json")
        model = _json(base / "self_only_mlp/run_config.json")
        validation = _json(base / "self_only_mlp/validation_metrics.json")
        for doc in (summary, config, model, validation, validation.get("split", {}), _json(base / "self_only_mlp/reproducibility_metadata.json")):
            if doc.get("test_labels_parsed") is not False or doc.get("test_split_membership_accessed") is not False:
                raise InputError(f"Seed {seed} lacks explicit safe test-boundary metadata")
        preflight = config.get("preflight", {})
        if summary.get("experiment") != f"amlsim_v2_self_only_mlp_convergence_90_seed{seed}":
            raise InputError(f"MLP experiment identity mismatch: {seed}")
        if (summary.get("seed"), config.get("seed"), model.get("seed")) != (seed, seed, seed):
            raise InputError(f"MLP model seed mismatch: {seed}")
        if summary.get("split_seed") != 2027 or preflight.get("split_assignments_sha256") != SPLIT_SHA or preflight.get("feature_file_sha256") != FEATURE_SHA or preflight.get("train_validation_label_sha256") != LABEL_SHA:
            raise InputError(f"MLP split/data hashes mismatch: {seed}")
        if summary.get("feature_names") != FEATURES or model.get("feature_names") != FEATURES:
            raise InputError(f"MLP feature order mismatch: {seed}")
        fixed = {"epochs": 90, "epoch_budget_limit": 90, "patience": 10, "dropout": 0.1, "learning_rate": 1e-3, "weight_decay": 1e-4, "class_weight": "balanced"}
        if any(model.get(key) != value for key, value in fixed.items()):
            raise InputError(f"MLP training settings mismatch: {seed}")
        if abs(float(model.get("training_positive_weight", float("nan"))) - 10.090573012939002) > 1e-10:
            raise InputError(f"MLP training class weight mismatch: {seed}")
        if summary.get("selected_checkpoint_epoch") != validation.get("selected_epoch"):
            raise InputError(f"MLP selected epoch mismatch: {seed}")
        metrics = validation.get("metrics", {})
        reported = summary.get("selected_validation_metrics", {})
        result[seed] = {"selected_epoch": validation["selected_epoch"], **{k: float(metrics[k]) for k in ("pr_auc_average_precision", "roc_auc", "f1", "threshold")}}
        if any(abs(result[seed][key] - float(reported.get(key, float("nan")))) > 1e-10 for key in ("pr_auc_average_precision", "roc_auc", "f1", "threshold")):
            raise InputError(f"MLP summary/validation metric mismatch: {seed}")
    ref = _json(root / "aggregated_existing_runs/reference_metadata.json")
    if ref.get("seed") != 2027 or ref.get("split_seed") != 2027 or ref.get("split_assignments_sha256") != SPLIT_SHA or ref.get("feature_file_sha256") != FEATURE_SHA or ref.get("train_validation_label_sha256") != LABEL_SHA or ref.get("feature_names") != FEATURES:
        raise InputError("Seed-2027 reference metadata mismatch")
    if ref.get("test_labels_parsed") is not False or ref.get("test_split_membership_accessed") is not False:
        raise InputError("Seed-2027 reference test-boundary flags are missing")
    if ref.get("selected_checkpoint_epoch") != 90:
        raise InputError("Seed-2027 reference selected epoch mismatch")
    expected_reference = {"pr_auc_average_precision": 0.7261418027091231, "roc_auc": 0.9004437157022378, "f1": 0.7228525121555915, "threshold": 0.7103161215782166}
    if any(abs(float(ref.get("selected_validation_metrics", {}).get(key, float("nan"))) - value) > 1e-10 for key, value in expected_reference.items()):
        raise InputError("Seed-2027 reference metrics do not match the audited run")
    result[2027] = {"selected_epoch": ref["selected_checkpoint_epoch"], **{k: float(ref["selected_validation_metrics"][k]) for k in ("pr_auc_average_precision", "roc_auc", "f1", "threshold")}}
    return result


def run(*, data_root: Path, mlp_root: Path, output_dir: Path, device: str = "cuda") -> dict[str, Any]:
    data_root, mlp_root, output_dir = Path(data_root).resolve(), Path(mlp_root).resolve(), Path(output_dir).resolve()
    if Path(output_dir).exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    if output_dir == mlp_root or mlp_root in output_dir.parents or output_dir == data_root or data_root in output_dir.parents or output_dir in data_root.parents:
        raise InputError("Output directory must be separate from MLP artifacts and the safe input bundle")
    mlp = load_mlp_results(mlp_root)
    required = ("split_manifest_kaggle.json", "feature_schema_v2.json", "primary_account_features_v2.csv", "transactions.csv", "train_validation_labels.csv")
    missing = [name for name in required if not (data_root / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing safe-bundle files: " + ", ".join(missing))
    _preflight_safe_bundle(data_root)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in SEEDS:
        graph = sage.run_training(manifest_path=data_root / required[0], schema_path=data_root / required[1], features_path=data_root / required[2], transactions_path=data_root / required[3], labels_path=data_root / required[4], output_dir=output_dir / f"graphsage_seed{seed}", hidden_channels=16, dropout=0.1, learning_rate=1e-3, weight_decay=1e-4, epochs=90, patience=10, class_weight="balanced", seed=seed, device_name=device)
        gm = graph["validation_metrics"]
        config = graph["config"]
        if config.get("seed") != seed or config.get("split_seed") != 2027 or config.get("split_assignments_sha256") != SPLIT_SHA or config.get("feature_names") != FEATURES:
            raise InputError(f"GraphSAGE run configuration mismatch: {seed}")
        sage_settings = {"epochs": 90, "patience": 10, "hidden_channels": 16, "dropout": 0.1, "learning_rate": 1e-3, "weight_decay": 1e-4, "class_weight": "balanced"}
        if any(config.get(key) != value for key, value in sage_settings.items()) or abs(float(config.get("training_positive_weight", float("nan"))) - 10.090573012939002) > 1e-10:
            raise InputError(f"GraphSAGE optimization or class-weight mismatch: {seed}")
        gr = {"selected_epoch": graph["selected_epoch"], **{k: float(gm[k]) for k in ("pr_auc_average_precision", "roc_auc", "f1", "threshold")}}
        rows.append({"seed": seed, "mlp": mlp[seed], "graphsage": gr, "delta_pr_auc": gr["pr_auc_average_precision"] - mlp[seed]["pr_auc_average_precision"], "delta_roc_auc": gr["roc_auc"] - mlp[seed]["roc_auc"]})
    mean_ap = mean(x["delta_pr_auc"] for x in rows)
    mean_roc = mean(x["delta_roc_auc"] for x in rows)
    positive = sum(x["delta_pr_auc"] > 0 for x in rows)
    summary = {"experiment": "amlsim_v2_self_only_mlp_vs_directional_graphsage_90_seed_paired", "model_seeds": list(SEEDS), "split_seed": 2027, "epochs_max": 90, "patience": 10, "paired_results": rows, "decision_criteria": {"mean_pr_auc_gain_min": 0.02, "mean_roc_auc_delta_min": -0.02, "positive_pr_auc_seeds_min": 3}, "decision": {"mean_pr_auc_delta": mean_ap, "mean_roc_auc_delta": mean_roc, "positive_pr_auc_seeds": positive, "graphsage_adds_validation_signal": mean_ap >= 0.02 and mean_roc >= -0.02 and positive >= 3}, "test_split_membership_accessed": False, "test_labels_parsed": False}
    fd, tmp = tempfile.mkstemp(dir=output_dir, prefix=".paired-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, output_dir / "paired_comparison.json")
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    with (output_dir / "paired_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["seed", "mlp_selected_epoch", "graphsage_selected_epoch", "mlp_pr_auc_average_precision", "graphsage_pr_auc_average_precision", "delta_pr_auc", "mlp_roc_auc", "graphsage_roc_auc", "delta_roc_auc", "mlp_f1", "graphsage_f1", "mlp_threshold", "graphsage_threshold"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({"seed": row["seed"], "mlp_selected_epoch": row["mlp"]["selected_epoch"], "graphsage_selected_epoch": row["graphsage"]["selected_epoch"], **{f"mlp_{k}": row["mlp"][k] for k in ("pr_auc_average_precision", "roc_auc", "f1", "threshold")}, **{f"graphsage_{k}": row["graphsage"][k] for k in ("pr_auc_average_precision", "roc_auc", "f1", "threshold")}, "delta_pr_auc": row["delta_pr_auc"], "delta_roc_auc": row["delta_roc_auc"]})
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DATA_DEFAULT)
    p.add_argument("--mlp-artifacts-dir", type=Path, default=MLP_DEFAULT)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    a = p.parse_args()
    print(json.dumps(run(data_root=a.data_root, mlp_root=a.mlp_artifacts_dir, output_dir=a.output_dir, device=a.device), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
