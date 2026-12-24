"""Run a controlled, validation-only self-feature MLP vs directional GraphSAGE comparison."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor, nn

from src.graph.models.graphsage import DirectedGraphSAGE
from src.graph.models.self_only_mlp import SelfOnlyMLP
from src.graph.train_amlsim_graphsage import (
    fit_train_feature_normalizer,
    load_allowed_split_ids,
    load_primary_features,
    load_train_validation_labels,
    run_training as run_graphsage_training,
    seed_everything,
    select_f1_threshold,
    sha256_file,
    sha256_json,
    validation_metrics,
)

DEFAULT_DATA_ROOT = Path("/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe")
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/graphguard_amlsim_v2_self_vs_graphsage_seed2027")
BASELINE_EXPERIMENT_NAME = "amlsim_v2_self_only_mlp_vs_directional_graphsage"
SEED = 2027
GRAPH_HIDDEN_CHANNELS = 16
MLP_HIDDEN_CHANNELS = 48
DROPOUT = 0.1
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CLASS_WEIGHT = "balanced"
MAX_EPOCHS = 30
PATIENCE = 10


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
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


def train_mlp_one_epoch(
    model: nn.Module,
    x: Tensor,
    train_indices: Tensor,
    train_labels: Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    """Update from training-node rows and labels only."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = criterion(logits[train_indices], train_labels)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def run_mlp_training(
    *, manifest_path: Path, schema_path: Path, features_path: Path,
    labels_path: Path, output_dir: Path, epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE, seed: int = SEED, device_name: str = "cuda",
    max_epoch_budget: int = MAX_EPOCHS,
) -> dict[str, Any]:
    """Fit the MLP under the same split, normalization, loss, and selection policy as GraphSAGE."""
    if max_epoch_budget < 1 or not 1 <= epochs <= max_epoch_budget:
        raise ValueError(f"epochs must be between 1 and the configured budget {max_epoch_budget}")
    if patience < 1:
        raise ValueError("patience must be positive")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing model output directory: {output_dir}")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    seed_everything(seed)

    train_ids, validation_ids, split_seed, split_digest = load_allowed_split_ids(manifest_path)
    node_ids, feature_names, raw_features = load_primary_features(schema_path, features_path)
    node_to_index = {node_id: index for index, node_id in enumerate(node_ids)}
    if (set(train_ids) | set(validation_ids)) - set(node_to_index):
        raise ValueError("The split references nodes missing from primary features")
    train_indices_np = np.asarray([node_to_index[node] for node in train_ids], dtype=np.int64)
    validation_indices_np = np.asarray([node_to_index[node] for node in validation_ids], dtype=np.int64)
    normalized, scaler_mean, scaler_scale = fit_train_feature_normalizer(raw_features, train_indices_np)

    train_label_map, validation_label_map = load_train_validation_labels(labels_path, train_ids, validation_ids)
    y_train_np = np.asarray([train_label_map[node] for node in train_ids], dtype=np.float32)
    y_validation = np.asarray([validation_label_map[node] for node in validation_ids], dtype=np.int64)
    counts = Counter(int(value) for value in y_train_np)
    if set(counts) != {0, 1} or len(np.unique(y_validation)) != 2:
        raise ValueError("Training and validation must each contain both classes")
    positive_weight = float(counts[0] / counts[1])

    x = torch.from_numpy(normalized).to(device)
    train_indices = torch.as_tensor(train_indices_np, dtype=torch.long, device=device)
    validation_indices = torch.as_tensor(validation_indices_np, dtype=torch.long, device=device)
    train_labels = torch.as_tensor(y_train_np, dtype=torch.float32, device=device)
    model = SelfOnlyMLP(len(feature_names), MLP_HIDDEN_CHANNELS, DROPOUT).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, dtype=torch.float32, device=device))

    config = {
        "architecture": "two-hidden-layer self-only MLP; no graph message passing",
        "hidden_channels": MLP_HIDDEN_CHANNELS,
        "parameter_count": parameter_count,
        "dropout": DROPOUT, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "epochs": epochs, "epoch_budget_limit": max_epoch_budget,
        "patience": patience, "class_weight": CLASS_WEIGHT,
        "training_positive_weight": positive_weight, "seed": seed,
        "feature_count": len(feature_names), "feature_names": feature_names,
        "split_seed": split_seed, "split_assignments_sha256": split_digest,
        "device": str(device), "num_nodes_in_feature_table": len(node_ids),
        "test_split_membership_accessed": False, "test_labels_parsed": False,
        "node_id_boundary": "feature-table node IDs are used only to align transductive feature rows; test partition IDs are never read from the manifest",
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    _atomic_json(output_dir / "run_config.json", {**config, "config_digest": sha256_json(config)})
    _atomic_json(output_dir / "feature_normalization.json", {
        "fit_scope": "training node indices only", "feature_names": feature_names,
        "mean_by_feature": dict(zip(feature_names, map(float, scaler_mean))),
        "scale_by_feature": dict(zip(feature_names, map(float, scaler_scale))),
    })

    best_ap, best_roc, best_epoch, bad_epochs = -1.0, -1.0, 0, 0
    best_state: dict[str, Tensor] | None = None
    best_scores: np.ndarray | None = None
    log_path = output_dir / "training_log.jsonl"
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        for epoch in range(1, epochs + 1):
            loss = train_mlp_one_epoch(model, x, train_indices, train_labels, optimizer, criterion)
            model.eval()
            with torch.no_grad():
                logits = model(x)[validation_indices]
                scores = torch.sigmoid(logits).cpu().numpy()
            ap = float(average_precision_score(y_validation, scores))
            roc = float(roc_auc_score(y_validation, scores))
            improved = (ap, roc) > (best_ap, best_roc)
            if improved:
                best_ap, best_roc, best_epoch, bad_epochs = ap, roc, epoch, 0
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                best_scores = scores.astype(np.float64, copy=True)
            else:
                bad_epochs += 1
            log.write(json.dumps({
                "epoch": epoch, "train_loss": loss, "validation_pr_auc": ap,
                "validation_roc_auc": roc, "best_epoch": best_epoch,
                "best_pr_auc": best_ap, "early_stopping_bad_epochs": bad_epochs,
            }, sort_keys=True) + "\n")
            log.flush()
            os.fsync(log.fileno())
            checkpoint = {
                "model_state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
                "best_epoch": best_epoch, "best_ap": best_ap, "best_roc": best_roc,
                "bad_epochs": bad_epochs, "best_state_dict": best_state,
                "best_validation_scores": best_scores, "config": config,
            }
            torch.save(checkpoint, output_dir / "latest_checkpoint.pt")
            if improved:
                torch.save({"model_state_dict": best_state, "config": config, "best_epoch": best_epoch}, output_dir / "best_checkpoint.pt")
            if bad_epochs >= patience:
                break

    if best_state is None or best_scores is None:
        raise RuntimeError("Training ended without a best MLP state")
    threshold = select_f1_threshold(y_validation, best_scores)
    metrics = validation_metrics(y_validation, best_scores, threshold)
    _atomic_json(output_dir / "validation_metrics.json", {
        "split": {"name": "benchmark_v2_stratified", "seed": split_seed,
                  "train_nodes": len(train_ids), "validation_nodes": len(validation_ids),
                  "test_split_membership_accessed": False, "test_labels_parsed": False},
        "selected_epoch": best_epoch, "metrics": metrics,
        "train_class_counts": {str(label): count for label, count in sorted(counts.items())},
    })
    with (output_dir / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["nodeid", "isFraud_validation_only", "score", "prediction"])
        writer.writerows((node_id, int(label), format(float(score), ".10g"), int(score >= threshold))
                         for node_id, label, score in zip(validation_ids, y_validation, best_scores))
    _atomic_json(output_dir / "reproducibility_metadata.json", {
        "seed": seed, "torch": torch.__version__, "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "python": sys.version.split()[0],
        "device": str(device), "cuda_version": torch.version.cuda,
        "feature_file_sha256": sha256_file(features_path),
        "split_assignment_sha256": split_digest,
        "training_validation_label_sha256": sha256_json({"train": train_label_map, "validation": validation_label_map}),
        "test_split_membership_accessed": False, "test_labels_parsed": False,
    })
    return {"config": config, "selected_epoch": best_epoch, "validation_metrics": metrics,
            "output_dir": str(output_dir), "parameter_count": parameter_count}


def run_comparison(
    *, data_root: Path = DEFAULT_DATA_ROOT, output_dir: Path = DEFAULT_OUTPUT_DIR,
    epochs: int = MAX_EPOCHS, patience: int = PATIENCE, seed: int = SEED,
    device_name: str = "cuda", max_epoch_budget: int = MAX_EPOCHS,
    experiment_name: str = BASELINE_EXPERIMENT_NAME,
) -> dict[str, Any]:
    """Run both validation-only arms and write a side-by-side summary."""
    if max_epoch_budget < 1 or not 1 <= epochs <= max_epoch_budget:
        raise ValueError(f"epochs must be between 1 and the configured budget {max_epoch_budget}")
    if not experiment_name.strip():
        raise ValueError("experiment_name must be non-empty")
    if patience < 1:
        raise ValueError("patience must be positive")
    manifest = data_root / "split_manifest_kaggle.json"
    schema = data_root / "feature_schema_v2.json"
    features = data_root / "primary_account_features_v2.csv"
    transactions = data_root / "transactions.csv"
    labels = data_root / "train_validation_labels.csv"
    missing = [str(path) for path in (manifest, schema, features, transactions, labels) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Safe Kaggle bundle inputs missing: {missing}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing comparison directory: {output_dir}")
    output_dir.mkdir(parents=True)
    try:
        mlp_result = run_mlp_training(
            manifest_path=manifest, schema_path=schema, features_path=features,
            labels_path=labels, output_dir=output_dir / "self_only_mlp",
            epochs=epochs, patience=patience, seed=seed, device_name=device_name,
            max_epoch_budget=max_epoch_budget,
        )
        sage_result = run_graphsage_training(
            manifest_path=manifest, schema_path=schema, features_path=features,
            transactions_path=transactions, labels_path=labels,
            output_dir=output_dir / "graphsage", hidden_channels=GRAPH_HIDDEN_CHANNELS,
            dropout=DROPOUT, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
            epochs=epochs, patience=patience, class_weight=CLASS_WEIGHT,
            seed=seed, device_name=device_name,
        )
        mlp_norm = json.loads((output_dir / "self_only_mlp" / "feature_normalization.json").read_text(encoding="utf-8"))
        sage_norm = json.loads((output_dir / "graphsage" / "feature_normalization.json").read_text(encoding="utf-8"))
        if mlp_norm != sage_norm:
            raise RuntimeError("Model arms did not use identical training-only normalization")
        mlp_metrics, sage_metrics = mlp_result["validation_metrics"], sage_result["validation_metrics"]
        sage_parameter_count = sum(
            parameter.numel()
            for parameter in DirectedGraphSAGE(19, GRAPH_HIDDEN_CHANNELS, DROPOUT).parameters()
        )
        rows = []
        for name, result in (("self_only_mlp", mlp_result), ("graphsage", sage_result)):
            metric = result["validation_metrics"]
            rows.append({
                "model": name,
                "parameter_count": mlp_result["parameter_count"] if name == "self_only_mlp" else sage_parameter_count,
                "selected_epoch": result["selected_epoch"],
                "pr_auc_average_precision": metric["pr_auc_average_precision"],
                "roc_auc": metric["roc_auc"], "precision": metric["precision"],
                "recall": metric["recall"], "f1": metric["f1"],
                "false_positive_rate": metric["false_positive_rate"], "threshold": metric["threshold"],
            })
        comparison = {
            "experiment": experiment_name,
            "protocol_changed": False, "primary_metric": "validation PR-AUC / average precision",
            "declared_graphsage_gain_criterion": {"minimum_absolute_pr_auc_gain": 0.02,
                                                    "maximum_acceptable_roc_auc_drop": 0.02},
            "shared_settings": {"seed": seed, "split_seed": int(mlp_result["config"]["split_seed"]),
                                "split_assignments_sha256": mlp_result["config"]["split_assignments_sha256"],
                                "feature_names": mlp_result["config"]["feature_names"],
                                "normalization_fit_scope": "training nodes only", "class_weight": CLASS_WEIGHT,
                                "training_positive_weight": mlp_result["config"]["training_positive_weight"],
                                "dropout": DROPOUT, "learning_rate": LEARNING_RATE,
                                "weight_decay": WEIGHT_DECAY, "epochs_max": epochs, "patience": patience,
                                "epoch_budget_limit": max_epoch_budget,
                                "test_split_membership_accessed": False, "test_labels_parsed": False},
            "results": rows,
            "delta_graphsage_minus_mlp": {
                "pr_auc_average_precision": sage_metrics["pr_auc_average_precision"] - mlp_metrics["pr_auc_average_precision"],
                "roc_auc": sage_metrics["roc_auc"] - mlp_metrics["roc_auc"],
            },
            "interpretation": "Validation comparison only; the declared margin is a practical screen, not a significance test or real-world performance claim.",
        }
        _atomic_json(output_dir / "comparison.json", comparison)
        with (output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return comparison
    except Exception:
        # Keep partial outputs for recovery and diagnosis; never erase run artifacts.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(run_comparison(
        data_root=args.data_root, output_dir=args.output_dir, epochs=args.epochs,
        patience=args.patience, seed=args.seed, device_name=args.device,
    ), indent=2, sort_keys=True))
    print("Test split membership and test labels were not accessed.")


if __name__ == "__main__":
    main()
