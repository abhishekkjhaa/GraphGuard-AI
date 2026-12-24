"""Run the separate 60-epoch AMLSim v2 MLP vs GraphSAGE sensitivity experiment."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from src.graph.compare_amlsim_self_only_vs_graphsage import (
    DEFAULT_DATA_ROOT,
    run_comparison,
)

EXPERIMENT_NAME = "amlsim_v2_mlp_vs_graphsage_epoch_budget_sensitivity_60"
MAX_EPOCHS = 60
PATIENCE = 10
SEED = 2027
DEFAULT_OUTPUT_DIR = Path(
    "/kaggle/working/graphguard_amlsim_v2_self_vs_graphsage_epoch_budget_sensitivity_seed2027"
)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def summarize_epoch_curves(output_dir: Path, comparison: dict[str, Any]) -> dict[str, Any]:
    """Summarize validation AP/ROC maxima separately without changing selection."""
    result_by_model = {row["model"]: row for row in comparison["results"]}
    models: dict[str, Any] = {}
    for model_name in ("self_only_mlp", "graphsage"):
        log_path = output_dir / model_name / "training_log.jsonl"
        with log_path.open("r", encoding="utf-8") as stream:
            curve = [json.loads(line) for line in stream if line.strip()]
        if not curve:
            raise ValueError(f"Training log is empty for {model_name}")
        best_ap = max(float(row["validation_pr_auc"]) for row in curve)
        best_roc = max(float(row["validation_roc_auc"]) for row in curve)
        best_ap_epochs = [int(row["epoch"]) for row in curve if float(row["validation_pr_auc"]) == best_ap]
        best_roc_epochs = [int(row["epoch"]) for row in curve if float(row["validation_roc_auc"]) == best_roc]
        selected = result_by_model[model_name]
        rule_selected = max(
            curve,
            key=lambda row: (float(row["validation_pr_auc"]), float(row["validation_roc_auc"])),
        )
        if int(selected["selected_epoch"]) != int(rule_selected["epoch"]):
            raise ValueError(f"Selected checkpoint does not match the existing AP/ROC rule for {model_name}")
        metrics = json.loads((output_dir / model_name / "validation_metrics.json").read_text(encoding="utf-8"))
        models[model_name] = {
            "epochs_logged": len(curve),
            "last_logged_epoch": int(curve[-1]["epoch"]),
            "stopped_before_maximum": len(curve) < MAX_EPOCHS,
            "best_validation_pr_auc": best_ap,
            "best_validation_pr_auc_epochs": best_ap_epochs,
            "best_validation_pr_auc_epoch_first": best_ap_epochs[0],
            "best_validation_roc_auc": best_roc,
            "best_validation_roc_auc_epochs": best_roc_epochs,
            "best_validation_roc_auc_epoch_first": best_roc_epochs[0],
            "selected_checkpoint_epoch": int(selected["selected_epoch"]),
            "selected_checkpoint_rule": "lexicographic validation PR-AUC, then ROC-AUC",
            "selected_checkpoint_pr_auc": float(selected["pr_auc_average_precision"]),
            "selected_checkpoint_roc_auc": float(selected["roc_auc"]),
            "selected_validation_f1_threshold": float(metrics["metrics"]["threshold"]),
        }
    summary = {
        "experiment": EXPERIMENT_NAME,
        "seed": SEED,
        "max_epoch_budget": MAX_EPOCHS,
        "patience": PATIENCE,
        "split_assignments_sha256": comparison["shared_settings"]["split_assignments_sha256"],
        "feature_names": comparison["shared_settings"]["feature_names"],
        "threshold_rule": "Existing validation F1 selection; no threshold was changed for this summary.",
        "test_split_membership_accessed": False,
        "test_labels_parsed": False,
        "models": models,
    }
    _write_json(output_dir / "epoch_budget_sensitivity_summary.json", summary)
    return summary


def run_epoch_budget_sensitivity(
    *, data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    device_name: str = "cuda",
) -> dict[str, Any]:
    """Run both original training loops with only the epoch budget raised to 60."""
    comparison = run_comparison(
        data_root=data_root,
        output_dir=output_dir,
        epochs=MAX_EPOCHS,
        patience=PATIENCE,
        seed=SEED,
        device_name=device_name,
        max_epoch_budget=MAX_EPOCHS,
        experiment_name=EXPERIMENT_NAME,
    )
    summary = summarize_epoch_curves(output_dir, comparison)
    return {"comparison": comparison, "epoch_budget_sensitivity": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    result = run_epoch_budget_sensitivity(
        data_root=args.data_root,
        output_dir=args.output_dir,
        device_name=args.device,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    print("Test split membership and test labels were not accessed.")


if __name__ == "__main__":
    main()
