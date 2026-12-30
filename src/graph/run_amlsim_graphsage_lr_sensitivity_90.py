"""Run a four-seed GraphSAGE learning-rate sensitivity comparison on AMLSim v2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any, Mapping

from src.graph import run_amlsim_mlp_graphsage_90_comparison as paired
from src.graph import train_amlsim_graphsage as sage

SEEDS = (42, 123, 2026, 2027)
REFERENCE_LEARNING_RATE = 1e-3
SENSITIVITY_LEARNING_RATE = 5e-4
REFERENCE_PR_AUC = {42: 0.7410, 123: 0.7629, 2026: 0.7800, 2027: 0.4431}
REFERENCE_SELECTED_EPOCH = {42: 90, 123: 90, 2026: 90, 2027: 17}
REFERENCE_PR_AUC_TOLERANCE = 5.1e-5  # Supplied reference values are rounded to four decimals.
HIDDEN_CHANNELS = 16
DROPOUT = 0.1
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 90
PATIENCE = 10
CLASS_WEIGHT = "balanced"
DEFAULT_DATA_DIR = Path("/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe")
DEFAULT_REFERENCE_DIR = Path("/kaggle/working/graphguard_amlsim_mlp_graphsage_90_comparison")
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/graphguard_amlsim_v2_graphsage_lr0005_sensitivity_90")
EXPERIMENT_NAME = "amlsim_v2_graphsage_learning_rate_sensitivity_90"


class ExperimentInputError(ValueError):
    """Raised when an input bundle or reference run violates the fixed protocol."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentInputError(f"Cannot read valid JSON artifact: {path}") from exc
    if not isinstance(payload, dict):
        raise ExperimentInputError(f"Expected a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _expected_run_config(seed: int, learning_rate: float) -> dict[str, Any]:
    return {
        "seed": seed,
        "split_seed": 2027,
        "split_assignments_sha256": paired.SPLIT_SHA,
        "feature_names": paired.FEATURES,
        "architecture": "two-layer directional mean GraphSAGE",
        "hidden_channels": HIDDEN_CHANNELS,
        "dropout": DROPOUT,
        "learning_rate": learning_rate,
        "weight_decay": WEIGHT_DECAY,
        "epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "class_weight": CLASS_WEIGHT,
        "training_positive_weight": 10.090573012939002,
    }


def _check_run_config(config: Mapping[str, Any], seed: int, learning_rate: float, context: str) -> None:
    expected = _expected_run_config(seed, learning_rate)
    mismatches = [key for key, value in expected.items() if config.get(key) != value]
    if mismatches:
        raise ExperimentInputError(f"{context} config mismatch for seed {seed}: {', '.join(mismatches)}")
    if config.get("test_labels_parsed") is not False:
        raise ExperimentInputError(f"{context} must explicitly record test_labels_parsed=false for seed {seed}")


def _metric_payload(value: Mapping[str, Any], context: str, seed: int) -> dict[str, float | int]:
    try:
        result: dict[str, float | int] = {
            "selected_epoch": int(value["selected_epoch"]),
            "pr_auc_average_precision": float(value["pr_auc_average_precision"]),
            "roc_auc": float(value["roc_auc"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ExperimentInputError(f"Missing or invalid {context} metrics for seed {seed}") from exc
    if result["selected_epoch"] < 1 or any(not 0.0 <= float(result[k]) <= 1.0 for k in ("pr_auc_average_precision", "roc_auc")):
        raise ExperimentInputError(f"Out-of-range {context} metrics for seed {seed}")
    return result


def _load_normalization(path: Path, seed: int) -> dict[str, Any]:
    normalization = _json(path)
    if normalization.get("fit_scope") != "training node indices only" or normalization.get("feature_names") != paired.FEATURES:
        raise ExperimentInputError(f"Train-only normalization metadata mismatch for seed {seed}")
    means, scales = normalization.get("mean_by_feature"), normalization.get("scale_by_feature")
    if (not isinstance(means, dict) or not isinstance(scales, dict) or
            set(means) != set(paired.FEATURES) or set(scales) != set(paired.FEATURES)):
        raise ExperimentInputError(f"Normalization feature order mismatch for seed {seed}")
    return normalization


def load_reference_results(reference_dir: Path) -> tuple[dict[int, dict[str, Any]], dict[str, str]]:
    """Validate the existing 0.001 four-seed paired GraphSAGE run without modifying it."""
    root = Path(reference_dir).resolve(strict=True)
    summary_path = root / "paired_comparison.json"
    summary = _json(summary_path)
    if (summary.get("experiment") != "amlsim_v2_self_only_mlp_vs_directional_graphsage_90_seed_paired" or
            summary.get("model_seeds") != list(SEEDS) or summary.get("split_seed") != 2027 or
            summary.get("epochs_max") != MAX_EPOCHS or summary.get("patience") != PATIENCE or
            summary.get("test_labels_parsed") is not False or
            summary.get("test_split_membership_accessed") is not False):
        raise ExperimentInputError("Reference paired summary has invalid experiment, seed, split, budget, or test-boundary metadata")
    rows = summary.get("paired_results")
    if not isinstance(rows, list) or len(rows) != len(SEEDS):
        raise ExperimentInputError("Reference summary must contain exactly four paired results")
    rows_by_seed: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("seed")) is not int or row["seed"] in rows_by_seed:
            raise ExperimentInputError("Reference summary contains an invalid or duplicate seed")
        rows_by_seed[row["seed"]] = row
    if set(rows_by_seed) != set(SEEDS):
        raise ExperimentInputError("Reference summary does not contain exactly seeds 42, 123, 2026, and 2027")

    results: dict[int, dict[str, Any]] = {}
    hashes = {"paired_comparison.json": _sha256(summary_path)}
    for seed in SEEDS:
        run_dir = root / f"graphsage_seed{seed}"
        config_path = run_dir / "run_config.json"
        metrics_path = run_dir / "validation_metrics.json"
        reproducibility_path = run_dir / "reproducibility_metadata.json"
        normalization_path = run_dir / "feature_normalization.json"
        config = _json(config_path)
        _check_run_config(config, seed, REFERENCE_LEARNING_RATE, "Reference GraphSAGE")
        _load_normalization(normalization_path, seed)
        validation = _json(metrics_path)
        reproducibility = _json(reproducibility_path)
        split_meta = validation.get("split", {})
        if (not isinstance(split_meta, dict) or split_meta.get("test_labels_parsed") is not False or
                reproducibility.get("test_labels_parsed") is not False or
                reproducibility.get("split_assignment_sha256") != paired.SPLIT_SHA or
                reproducibility.get("feature_file_sha256") != paired.FEATURE_SHA or
                reproducibility.get("training_validation_label_sha256") != paired.LABEL_SHA):
            raise ExperimentInputError(f"Reference reproducibility/test-boundary metadata mismatch for seed {seed}")
        metrics = validation.get("metrics")
        row_graph = rows_by_seed[seed].get("graphsage")
        if not isinstance(metrics, dict) or not isinstance(row_graph, dict):
            raise ExperimentInputError(f"Reference metrics are missing for seed {seed}")
        file_result = _metric_payload({"selected_epoch": validation.get("selected_epoch"), **metrics}, "run", seed)
        summary_result = _metric_payload({"selected_epoch": row_graph.get("selected_epoch"), **row_graph}, "summary", seed)
        if file_result != summary_result:
            raise ExperimentInputError(f"Reference summary and run metrics disagree for seed {seed}")
        if (file_result["selected_epoch"] != REFERENCE_SELECTED_EPOCH[seed] or
                abs(float(file_result["pr_auc_average_precision"]) - REFERENCE_PR_AUC[seed]) > REFERENCE_PR_AUC_TOLERANCE):
            raise ExperimentInputError(f"Reference run does not match the supplied audited seed-{seed} result")
        results[seed] = file_result
        for label, path in (("run_config", config_path), ("validation_metrics", metrics_path), ("reproducibility_metadata", reproducibility_path)):
            hashes[f"graphsage_seed{seed}/{label}.json"] = _sha256(path)
        hashes[f"graphsage_seed{seed}/feature_normalization.json"] = _sha256(normalization_path)
    return results, hashes


def _preflight(data_root: Path) -> None:
    """Use the existing safe-bundle preflight; it reads only train/validation targets."""
    paired._preflight_safe_bundle(data_root)


def _write_summary_csv(path: Path, results: list[dict[str, Any]], mean_ap: float, mean_roc: float) -> None:
    fields = ["seed", "reference_learning_rate", "sensitivity_learning_rate", "reference_selected_epoch",
              "sensitivity_selected_epoch", "reference_pr_auc", "sensitivity_pr_auc", "delta_pr_auc",
              "reference_roc_auc", "sensitivity_roc_auc", "delta_roc_auc"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in results:
            writer.writerow({
                "seed": row["seed"], "reference_learning_rate": REFERENCE_LEARNING_RATE,
                "sensitivity_learning_rate": SENSITIVITY_LEARNING_RATE,
                "reference_selected_epoch": row["reference"]["selected_epoch"],
                "sensitivity_selected_epoch": row["sensitivity"]["selected_epoch"],
                "reference_pr_auc": row["reference"]["pr_auc_average_precision"],
                "sensitivity_pr_auc": row["sensitivity"]["pr_auc_average_precision"],
                "delta_pr_auc": row["delta_pr_auc"],
                "reference_roc_auc": row["reference"]["roc_auc"],
                "sensitivity_roc_auc": row["sensitivity"]["roc_auc"],
                "delta_roc_auc": row["delta_roc_auc"],
            })
        writer.writerow({"seed": "MEAN", "delta_pr_auc": mean_ap, "delta_roc_auc": mean_roc})


def run(*, data_root: Path, reference_dir: Path, output_dir: Path, device: str = "cuda") -> dict[str, Any]:
    data_root, reference_dir, output_dir = Path(data_root).resolve(), Path(reference_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite sensitivity output: {output_dir}")
    if output_dir == reference_dir or reference_dir in output_dir.parents or output_dir in reference_dir.parents:
        raise ExperimentInputError("Sensitivity output and reference run directories must be separate")
    if output_dir == data_root or data_root in output_dir.parents or output_dir in data_root.parents:
        raise ExperimentInputError("Sensitivity output and safe dataset directories must be separate")

    reference, reference_hashes = load_reference_results(reference_dir)
    _preflight(data_root)
    output_dir.mkdir(parents=True, exist_ok=False)
    run_config = {
        "experiment": EXPERIMENT_NAME,
        "model_seeds": list(SEEDS),
        "split_seed": 2027,
        "feature_names": paired.FEATURES,
        "split_assignments_sha256": paired.SPLIT_SHA,
        "feature_file_sha256": paired.FEATURE_SHA,
        "train_validation_label_sha256": paired.LABEL_SHA,
        "reference_learning_rate": REFERENCE_LEARNING_RATE,
        "learning_rate": SENSITIVITY_LEARNING_RATE,
        "optimizer": "Adam",
        "hidden_channels": HIDDEN_CHANNELS,
        "dropout": DROPOUT,
        "weight_decay": WEIGHT_DECAY,
        "class_weight": CLASS_WEIGHT,
        "epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "threshold_selection": "existing validation F1 selection from GraphSAGE trainer",
        "normalization": "training nodes only, existing GraphSAGE trainer",
        "reference_artifact_sha256": reference_hashes,
        "test_labels_parsed": False,
        "test_split_membership_accessed": False,
    }
    _write_json(output_dir / "experiment_config.json", run_config)
    paired_results: list[dict[str, Any]] = []
    for seed in SEEDS:
        seed_output = output_dir / f"graphsage_seed{seed}"
        trained = sage.run_training(
            manifest_path=data_root / "split_manifest_kaggle.json",
            schema_path=data_root / "feature_schema_v2.json",
            features_path=data_root / "primary_account_features_v2.csv",
            transactions_path=data_root / "transactions.csv",
            labels_path=data_root / "train_validation_labels.csv",
            output_dir=seed_output,
            hidden_channels=HIDDEN_CHANNELS,
            dropout=DROPOUT,
            learning_rate=SENSITIVITY_LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            epochs=MAX_EPOCHS,
            patience=PATIENCE,
            class_weight=CLASS_WEIGHT,
            seed=seed,
            device_name=device,
        )
        config = trained["config"]
        _check_run_config(config, seed, SENSITIVITY_LEARNING_RATE, "Sensitivity GraphSAGE")
        if (config.get("split_assignments_sha256") != paired.SPLIT_SHA or config.get("feature_names") != paired.FEATURES):
            raise ExperimentInputError(f"Sensitivity split or feature schema mismatch for seed {seed}")
        reference_normalization = _load_normalization(reference_dir / f"graphsage_seed{seed}" / "feature_normalization.json", seed)
        sensitivity_normalization = _load_normalization(seed_output / "feature_normalization.json", seed)
        if sensitivity_normalization != reference_normalization:
            raise ExperimentInputError(f"Train-only feature normalization differs from reference for seed {seed}")
        sensitivity = _metric_payload({"selected_epoch": trained["selected_epoch"], **trained["validation_metrics"]}, "sensitivity", seed)
        baseline = reference[seed]
        paired_results.append({
            "seed": seed,
            "reference": baseline,
            "sensitivity": sensitivity,
            "delta_pr_auc": float(sensitivity["pr_auc_average_precision"]) - float(baseline["pr_auc_average_precision"]),
            "delta_roc_auc": float(sensitivity["roc_auc"]) - float(baseline["roc_auc"]),
        })

    mean_ap = mean(row["delta_pr_auc"] for row in paired_results)
    mean_roc = mean(row["delta_roc_auc"] for row in paired_results)
    summary = {
        "experiment": EXPERIMENT_NAME,
        "reference_learning_rate": REFERENCE_LEARNING_RATE,
        "sensitivity_learning_rate": SENSITIVITY_LEARNING_RATE,
        "model_seeds": list(SEEDS),
        "split_seed": 2027,
        "paired_results": paired_results,
        "mean_delta_pr_auc": mean_ap,
        "mean_delta_roc_auc": mean_roc,
        "test_labels_parsed": False,
        "test_split_membership_accessed": False,
        "interpretation": "Descriptive same-split, same-seed validation sensitivity; not evidence of real-world generalization or statistical significance.",
    }
    _write_summary_csv(output_dir / "learning_rate_sensitivity_summary.csv", paired_results, mean_ap, mean_roc)
    _write_json(output_dir / "learning_rate_sensitivity_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(run(data_root=args.data_root, reference_dir=args.reference_dir, output_dir=args.output_dir, device=args.device), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
