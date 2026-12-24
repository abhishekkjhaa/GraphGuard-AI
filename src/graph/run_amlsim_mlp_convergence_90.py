"""Run a separate 90-epoch AMLSim v2 self-only MLP convergence experiment."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from src.graph.compare_amlsim_self_only_vs_graphsage import (
    DEFAULT_DATA_ROOT,
    load_allowed_split_ids,
    load_primary_features,
    load_train_validation_labels,
    run_mlp_training,
    sha256_file,
    sha256_json,
)

EXPERIMENT_NAME = "amlsim_v2_self_only_mlp_convergence_90"
REFERENCE_EXPERIMENT = "amlsim_v2_mlp_vs_graphsage_epoch_budget_sensitivity_60"
SEED = 2027
SPLIT_SEED = 2027
MAX_EPOCHS = 90
PATIENCE = 10
DEFAULT_OUTPUT_DIR = Path(
    "/kaggle/working/graphguard_amlsim_v2_self_only_mlp_convergence_90_seed2027"
)
REFERENCE_SPLIT_SHA256 = "4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2"
REFERENCE_FEATURES_SHA256 = "d88bcd2afee7c46a925f5391f21b8dd97f6d29289a7af06110bf75c0b2e01efd"
REFERENCE_TRAIN_VALIDATION_LABELS_SHA256 = "5dc1b7772dcb899ed81cbc7812be506dab699956b8ea419465894ddecd7146c4"
REFERENCE_MLP_METRICS = {
    "pr_auc_average_precision": 0.6134264206197827,
    "roc_auc": 0.8699027692457595,
    "f1": 0.5894134477825465,
    "selected_epoch": 60,
    "threshold": 0.6641968488693237,
}
TARGETS = {
    "minimum_validation_pr_auc": 0.6441,
    "maximum_absolute_validation_roc_auc_deterioration": 0.01,
    "minimum_validation_f1": 0.6071,
}
PRIMARY_FEATURES = (
    "init_balance", "in_tx_count", "out_tx_count", "total_tx_count",
    "in_unique_counterparties", "out_unique_counterparties", "unique_counterparties",
    "in_value_sum", "out_value_sum", "in_value_mean", "out_value_mean", "net_inflow",
    "in_active_step_count", "out_active_step_count", "active_step_count",
    "first_seen_step", "last_seen_step", "reciprocal_counterparties", "self_loop_count",
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _preflight(data_root: Path) -> dict[str, Any]:
    manifest_path = data_root / "split_manifest_kaggle.json"
    schema_path = data_root / "feature_schema_v2.json"
    features_path = data_root / "primary_account_features_v2.csv"
    labels_path = data_root / "train_validation_labels.csv"
    required = (manifest_path, schema_path, features_path, labels_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing safe-bundle files: " + ", ".join(missing))

    train_ids, validation_ids, split_seed, split_digest = load_allowed_split_ids(manifest_path)
    if split_seed != SPLIT_SEED or split_digest != REFERENCE_SPLIT_SHA256:
        raise ValueError("Safe-bundle split does not match the 60-epoch reference")
    node_ids, feature_names, _ = load_primary_features(schema_path, features_path)
    if tuple(feature_names) != PRIMARY_FEATURES:
        raise ValueError("Primary feature order does not match the 60-epoch reference")
    train_labels, validation_labels = load_train_validation_labels(labels_path, train_ids, validation_ids)
    labels_digest = sha256_json({"train": train_labels, "validation": validation_labels})
    if labels_digest != REFERENCE_TRAIN_VALIDATION_LABELS_SHA256:
        raise ValueError("Train/validation labels do not match the 60-epoch reference")
    features_digest = sha256_file(features_path)
    if features_digest != REFERENCE_FEATURES_SHA256:
        raise ValueError("Primary feature file does not match the 60-epoch reference")
    return {
        "split_seed": split_seed,
        "split_assignments_sha256": split_digest,
        "feature_names": feature_names,
        "feature_file_sha256": features_digest,
        "train_validation_label_sha256": labels_digest,
        "train_nodes": len(train_ids),
        "validation_nodes": len(validation_ids),
        "feature_table_nodes": len(node_ids),
        "test_split_membership_accessed": False,
        "test_labels_parsed": False,
    }


def _summarize(output_dir: Path, training_result: dict[str, Any], preflight: dict[str, Any], model_seed: int) -> dict[str, Any]:
    model_dir = output_dir / "self_only_mlp"
    with (model_dir / "training_log.jsonl").open("r", encoding="utf-8") as stream:
        curve = [json.loads(line) for line in stream if line.strip()]
    if not curve:
        raise ValueError("Training log is empty")
    epochs = [int(row["epoch"]) for row in curve]
    if epochs != list(range(1, len(curve) + 1)):
        raise ValueError("Training log epochs are not consecutive from 1")
    best_ap = max(float(row["validation_pr_auc"]) for row in curve)
    best_roc = max(float(row["validation_roc_auc"]) for row in curve)
    ap_epochs = [int(row["epoch"]) for row in curve if float(row["validation_pr_auc"]) == best_ap]
    roc_epochs = [int(row["epoch"]) for row in curve if float(row["validation_roc_auc"]) == best_roc]
    selected_epoch = int(training_result["selected_epoch"])
    rule_selected = max(curve, key=lambda row: (float(row["validation_pr_auc"]), float(row["validation_roc_auc"])))
    if selected_epoch != int(rule_selected["epoch"]):
        raise ValueError("Selected checkpoint does not match validation PR-AUC then ROC-AUC rule")
    metrics = training_result["validation_metrics"]
    roc_deterioration = REFERENCE_MLP_METRICS["roc_auc"] - float(metrics["roc_auc"])
    targets_met = {
        "validation_pr_auc": float(metrics["pr_auc_average_precision"]) >= TARGETS["minimum_validation_pr_auc"],
        "roc_auc_deterioration": roc_deterioration <= TARGETS["maximum_absolute_validation_roc_auc_deterioration"],
        "validation_f1": float(metrics["f1"]) >= TARGETS["minimum_validation_f1"],
    }
    summary = {
        "experiment": EXPERIMENT_NAME if model_seed == SEED else f"{EXPERIMENT_NAME}_seed{model_seed}",
        "reference_experiment": REFERENCE_EXPERIMENT,
        "seed": model_seed,
        "split_seed": SPLIT_SEED,
        "maximum_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "epochs_executed": len(curve),
        "stopped_before_epoch_limit": len(curve) < MAX_EPOCHS,
        "split_assignments_sha256": preflight["split_assignments_sha256"],
        "feature_names": preflight["feature_names"],
        "best_validation_pr_auc": best_ap,
        "best_validation_pr_auc_epochs": ap_epochs,
        "best_validation_roc_auc": best_roc,
        "best_validation_roc_auc_epochs": roc_epochs,
        "selected_checkpoint_epoch": selected_epoch,
        "selected_checkpoint_rule": "lexicographic validation PR-AUC, then ROC-AUC",
        "selected_validation_metrics": metrics,
        "reference_mlp_metrics": REFERENCE_MLP_METRICS,
        "predeclared_targets": TARGETS,
        "roc_auc_deterioration_vs_reference": roc_deterioration,
        "targets_met": targets_met,
        "test_split_membership_accessed": False,
        "test_labels_parsed": False,
    }
    _write_json(output_dir / "convergence_summary.json", summary)
    return summary


def run_mlp_convergence_90(
    *, data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    device_name: str = "cuda",
    seed: int = SEED,
) -> dict[str, Any]:
    """Run the unchanged MLP trainer with a separate 90-epoch maximum."""
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {output_dir}")
    preflight = _preflight(data_root)
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(output_dir / "experiment_config.json", {
        "experiment": EXPERIMENT_NAME if seed == SEED else f"{EXPERIMENT_NAME}_seed{seed}",
        "reference_experiment": REFERENCE_EXPERIMENT,
        "seed": seed,
        "split_seed": SPLIT_SEED,
        "maximum_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "preflight": preflight,
        "reference_mlp_metrics": REFERENCE_MLP_METRICS,
        "predeclared_targets": TARGETS,
        "protocol_changes": [],
        "test_split_membership_accessed": False,
        "test_labels_parsed": False,
    })
    result = run_mlp_training(
        manifest_path=data_root / "split_manifest_kaggle.json",
        schema_path=data_root / "feature_schema_v2.json",
        features_path=data_root / "primary_account_features_v2.csv",
        labels_path=data_root / "train_validation_labels.csv",
        output_dir=output_dir / "self_only_mlp",
        epochs=MAX_EPOCHS,
        max_epoch_budget=MAX_EPOCHS,
        patience=PATIENCE,
        seed=seed,
        device_name=device_name,
    )
    summary = _summarize(output_dir, result, preflight, seed)
    return {"training": result, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    result = run_mlp_convergence_90(data_root=args.data_root, output_dir=args.output_dir, device_name=args.device, seed=args.seed)
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    print("Test split membership and test labels were not accessed.")


if __name__ == "__main__":
    main()
