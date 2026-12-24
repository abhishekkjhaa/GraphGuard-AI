"""Train a reproducible, transductive AMLSim v2 directed GraphSAGE baseline."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import sklearn
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import Tensor, nn

from src.graph.models.graphsage import DirectedGraphSAGE

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = ROOT / "data" / "processed" / "amlsim" / "benchmark_v2"
GRAPH_DIR = ROOT / "data" / "processed" / "amlsim" / "20K_fanin200cycle200"
KAGGLE_BUNDLE_DIR = ROOT / "data" / "processed" / "amlsim" / "kaggle_graphsage_v2_bundle"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "amlsim_benchmark_v2_graphsage_seed2027"
EXPERIMENTAL_FEATURES = {
    "repeated_in_pair_rows", "repeated_out_pair_rows",
    "exact_duplicate_in_rows", "exact_duplicate_out_rows",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_allowed_split_ids(manifest_path: Path) -> tuple[list[str], list[str], int, str]:
    """Read train/validation membership only; do not access test membership or counts."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != 2 or manifest.get("split_name") != "v2_stratified_random_node_split":
        raise ValueError("Expected the AMLSim benchmark v2 stratified manifest")
    split_ids = manifest["node_ids_by_split"]
    train_ids = list(split_ids["train"])
    validation_ids = list(split_ids["validation"])
    if not train_ids or not validation_ids:
        raise ValueError("Train and validation partitions must be non-empty")
    if len(set(train_ids)) != len(train_ids) or len(set(validation_ids)) != len(validation_ids):
        raise ValueError("Duplicate IDs in train or validation split")
    if set(train_ids) & set(validation_ids):
        raise ValueError("Train and validation splits overlap")
    return train_ids, validation_ids, int(manifest["seed"]), str(manifest["assignments_sha256"])


def load_primary_features(schema_path: Path, features_path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Load all primary feature rows as unlabeled transductive context."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    columns = list(schema["primary_feature_columns"])
    experimental = set(schema["experimental_proxy_sensitivity_columns"])
    forbidden = {"isFraud", "fraudStep", "nodeid", *EXPERIMENTAL_FEATURES}
    if len(columns) != 19 or len(set(columns)) != 19 or set(columns) & experimental or set(columns) & forbidden:
        raise ValueError("The primary feature schema must contain only 19 approved non-target features")
    records: dict[str, list[float]] = {}
    with features_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["nodeid", *columns]:
            raise ValueError("Primary feature CSV does not match feature_schema_v2.json")
        for row_number, row in enumerate(reader, start=2):
            node_id = row["nodeid"].strip()
            if not node_id or node_id in records:
                raise ValueError(f"Empty or duplicate feature node ID at row {row_number}")
            try:
                values = [float(row[name]) for name in columns]
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Invalid primary feature at row {row_number}") from exc
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite primary feature at row {row_number}")
            records[node_id] = values
    node_ids = sorted(records)
    matrix = np.asarray([records[node_id] for node_id in node_ids], dtype=np.float32)
    if not node_ids:
        raise ValueError("Primary feature table is empty")
    return node_ids, columns, matrix


def build_transaction_edge_index(transactions_path: Path, node_to_index: Mapping[str, int]) -> Tensor:
    """Build directed source->target edge columns, retaining every CSV row and duplicate."""
    edges: list[tuple[int, int]] = []
    with transactions_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sourceNodeId", "targetNodeId", "value", "time"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Prepared transaction CSV must include sourceNodeId,targetNodeId,value,time")
        for row_number, row in enumerate(reader, start=2):
            source, target = row["sourceNodeId"].strip(), row["targetNodeId"].strip()
            if source not in node_to_index or target not in node_to_index:
                raise ValueError(f"Unknown transaction endpoint at row {row_number}")
            # Validate prepared edge attributes although the baseline aggregates topology only.
            try:
                value = float(row["value"])
                time_step = int(row["time"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid transaction value/time at row {row_number}") from exc
            if not np.isfinite(value) or time_step < 0:
                raise ValueError(f"Invalid transaction value/time at row {row_number}")
            edges.append((node_to_index[source], node_to_index[target]))
    if not edges:
        raise ValueError("Transaction graph contains no edges")
    # This tensor is an edge list, not a simple adjacency: repeated pairs are intentional.
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def load_train_validation_labels(
    labels_path: Path, train_ids: Sequence[str], validation_ids: Sequence[str]
) -> tuple[dict[str, int], dict[str, int]]:
    """Parse only train/validation target cells; do not parse or retain other target fields."""
    train_set, validation_set = set(train_ids), set(validation_ids)
    if train_set & validation_set:
        raise ValueError("Train and validation label IDs overlap")
    train_labels: dict[str, int] = {}
    validation_labels: dict[str, int] = {}
    with labels_path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline().rstrip("\r\n")
        if header != "nodeid,isFraud":
            raise ValueError("Expected a nodeid,isFraud-only target file; fraudStep is forbidden")
        for line_number, raw_line in enumerate(stream, start=2):
            line = raw_line.rstrip("\r\n")
            separator = line.find(",")
            node_id = (line[:separator] if separator >= 0 else line).strip()
            if node_id in train_set:
                target_text = line[separator + 1:].partition(",")[0] if separator >= 0 else ""
                if target_text.strip() not in {"0", "1"} or node_id in train_labels:
                    raise ValueError(f"Invalid/duplicate training label at row {line_number}")
                train_labels[node_id] = int(target_text)
            elif node_id in validation_set:
                target_text = line[separator + 1:].partition(",")[0] if separator >= 0 else ""
                if target_text.strip() not in {"0", "1"} or node_id in validation_labels:
                    raise ValueError(f"Invalid/duplicate validation label at row {line_number}")
                validation_labels[node_id] = int(target_text)
            else:
                # Includes all test IDs: no target split, conversion, retention or checks.
                continue
    if set(train_labels) != train_set or set(validation_labels) != validation_set:
        raise ValueError("Selected train/validation label coverage is incomplete")
    return train_labels, validation_labels


def fit_train_feature_normalizer(x: np.ndarray, train_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize all transductive node features using training rows only."""
    train_indices_array = np.asarray(train_indices, dtype=np.int64)
    if train_indices_array.size == 0:
        raise ValueError("Cannot fit feature normalization without training nodes")
    mean = x[train_indices_array].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x[train_indices_array].std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-12] = 1.0
    normalized = ((x - mean) / scale).astype(np.float32)
    return normalized, mean, scale


def select_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.5
    candidates = []
    for index, threshold in enumerate(thresholds):
        p, r = float(precision[index]), float(recall[index])
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        candidates.append((f1, p, float(threshold)))
    best_f1 = max(item[0] for item in candidates)
    return max((item for item in candidates if np.isclose(item[0], best_f1)), key=lambda item: (item[1], item[2]))[2]


def validation_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    if len(np.unique(y_true)) != 2:
        raise ValueError("Validation labels must contain both classes")
    predictions = (scores >= threshold).astype(np.int64)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(item) for item in matrix.ravel())
    return {
        "pr_auc_average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion_matrix": {"labels": [0, 1], "matrix": [[tn, fp], [fn, tp]], "tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def train_one_epoch(
    model: nn.Module,
    x: Tensor,
    edge_index: Tensor,
    train_indices: Tensor,
    train_labels: Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    """Update gradients from training-node logits and labels only."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x, edge_index)
    loss = criterion(logits[train_indices], train_labels)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(temp_fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(dict(payload), temp_name)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _cpu_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def run_training(
    *, manifest_path: Path = KAGGLE_BUNDLE_DIR / "split_manifest_kaggle.json",
    schema_path: Path = KAGGLE_BUNDLE_DIR / "feature_schema_v2.json",
    features_path: Path = KAGGLE_BUNDLE_DIR / "primary_account_features_v2.csv",
    transactions_path: Path = KAGGLE_BUNDLE_DIR / "transactions.csv",
    labels_path: Path = KAGGLE_BUNDLE_DIR / "train_validation_labels.csv",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    hidden_channels: int = 64,
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 200,
    patience: int = 20,
    class_weight: str = "balanced",
    seed: int = 2027,
    device_name: str = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    """Run full-batch train/validation only. Primary test target cells are never parsed."""
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    if class_weight not in {"none", "balanced"}:
        raise ValueError("class_weight must be 'none' or 'balanced'")
    if output_dir.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite existing run directory: {output_dir}")
    if resume and not output_dir.is_dir():
        raise FileNotFoundError("--resume requires an existing run directory")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    seed_everything(seed)

    train_ids, validation_ids, split_seed, split_digest = load_allowed_split_ids(manifest_path)
    node_ids, feature_names, raw_features = load_primary_features(schema_path, features_path)
    node_to_index = {node_id: index for index, node_id in enumerate(node_ids)}
    missing_split_nodes = (set(train_ids) | set(validation_ids)) - set(node_to_index)
    if missing_split_nodes:
        raise ValueError(f"Feature rows missing for {len(missing_split_nodes)} train/validation nodes")
    train_index_np = np.asarray([node_to_index[node] for node in train_ids], dtype=np.int64)
    validation_index_np = np.asarray([node_to_index[node] for node in validation_ids], dtype=np.int64)
    x_normalized, scaler_mean, scaler_scale = fit_train_feature_normalizer(raw_features, train_index_np)
    train_label_map, validation_label_map = load_train_validation_labels(labels_path, train_ids, validation_ids)
    y_train_np = np.asarray([train_label_map[node] for node in train_ids], dtype=np.float32)
    y_validation_np = np.asarray([validation_label_map[node] for node in validation_ids], dtype=np.int64)
    train_counts = Counter(int(label) for label in y_train_np)
    if set(train_counts) != {0, 1} or len(np.unique(y_validation_np)) != 2:
        raise ValueError("Training and validation must each contain both classes")
    edge_index = build_transaction_edge_index(transactions_path, node_to_index)
    unique_directed_edges = len(set(zip(edge_index[0].tolist(), edge_index[1].tolist())))
    degree = torch.bincount(edge_index.reshape(-1), minlength=len(node_ids))
    isolated_count = int((degree == 0).sum())
    self_loop_count = int((edge_index[0] == edge_index[1]).sum())

    x = torch.from_numpy(x_normalized).to(device)
    edge_index = edge_index.to(device)
    train_indices = torch.as_tensor(train_index_np, dtype=torch.long, device=device)
    validation_indices = torch.as_tensor(validation_index_np, dtype=torch.long, device=device)
    train_labels = torch.as_tensor(y_train_np, dtype=torch.float32, device=device)
    y_validation = y_validation_np
    positive_weight = float(train_counts[0] / train_counts[1]) if class_weight == "balanced" else 1.0

    config = {
        "architecture": "two-layer directional mean GraphSAGE",
        "hidden_channels": hidden_channels, "dropout": dropout,
        "learning_rate": learning_rate, "weight_decay": weight_decay,
        "epochs": epochs, "patience": patience, "class_weight": class_weight,
        "training_positive_weight": positive_weight, "seed": seed,
        "feature_count": len(feature_names), "feature_names": feature_names,
        "split_seed": split_seed, "split_assignments_sha256": split_digest,
        "device": str(device), "num_nodes": len(node_ids), "transaction_rows": int(edge_index.shape[1]),
        "unique_directed_pairs": unique_directed_edges,
        "repeated_edge_rows_preserved": int(edge_index.shape[1]) - unique_directed_edges,
        "isolated_nodes": isolated_count, "self_loop_rows": self_loop_count,
        "test_labels_parsed": False,
    }
    config_digest = sha256_json(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "run_config.json"
    if resume:
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if saved_config.get("config_digest") != config_digest:
            raise ValueError("Resume configuration differs from the saved run configuration")
    else:
        _write_json(config_path, {**config, "config_digest": config_digest})
        _write_json(output_dir / "feature_normalization.json", {
            "fit_scope": "training node indices only", "feature_names": feature_names,
            "mean_by_feature": dict(zip(feature_names, map(float, scaler_mean))),
            "scale_by_feature": dict(zip(feature_names, map(float, scaler_scale))),
        })

    model = DirectedGraphSAGE(len(feature_names), hidden_channels, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    pos_weight_tensor = torch.tensor(positive_weight, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    start_epoch, best_ap, best_roc, best_epoch, bad_epochs = 1, -1.0, -1.0, 0, 0
    best_state: dict[str, Tensor] | None = None
    best_scores: np.ndarray | None = None
    latest_path = output_dir / "latest_checkpoint.pt"
    if resume:
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
        if checkpoint.get("config_digest") != config_digest:
            raise ValueError("Checkpoint configuration digest does not match this run")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_ap, best_roc = float(checkpoint["best_ap"]), float(checkpoint["best_roc"])
        best_epoch, bad_epochs = int(checkpoint["best_epoch"]), int(checkpoint["bad_epochs"])
        best_state = checkpoint["best_state_dict"]
        best_scores = checkpoint["best_validation_scores"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
    log_path = output_dir / "training_log.jsonl"
    log_mode = "a" if resume else "w"
    with log_path.open(log_mode, encoding="utf-8", newline="\n") as log_stream:
        for epoch in range(start_epoch, epochs + 1):
            train_loss = train_one_epoch(model, x, edge_index, train_indices, train_labels, optimizer, criterion)
            model.eval()
            with torch.no_grad():
                logits = model(x, edge_index)[validation_indices]
                scores = torch.sigmoid(logits).cpu().numpy()
            ap = float(average_precision_score(y_validation, scores))
            roc = float(roc_auc_score(y_validation, scores))
            is_better = (ap, roc) > (best_ap, best_roc)
            if is_better:
                best_ap, best_roc, best_epoch, bad_epochs = ap, roc, epoch, 0
                best_state = _cpu_state_dict(model)
                best_scores = scores.astype(np.float64, copy=True)
            else:
                bad_epochs += 1
            log_row = {"epoch": epoch, "train_loss": train_loss, "validation_pr_auc": ap,
                       "validation_roc_auc": roc, "best_epoch": best_epoch, "best_pr_auc": best_ap,
                       "early_stopping_bad_epochs": bad_epochs}
            log_stream.write(json.dumps(log_row, sort_keys=True) + "\n")
            log_stream.flush()
            os.fsync(log_stream.fileno())
            _save_checkpoint(latest_path, {
                "model_state_dict": _cpu_state_dict(model), "optimizer_state_dict": optimizer.state_dict(),
                "config": config, "config_digest": config_digest, "epoch": epoch,
                "best_ap": best_ap, "best_roc": best_roc, "best_epoch": best_epoch,
                "bad_epochs": bad_epochs, "best_state_dict": best_state,
                "best_validation_scores": best_scores,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            })
            if is_better:
                threshold = select_f1_threshold(y_validation, best_scores)
                _save_checkpoint(output_dir / "best_checkpoint.pt", {
                    "model_state_dict": best_state, "config": config, "config_digest": config_digest,
                    "best_epoch": best_epoch,
                    "best_validation_metrics": validation_metrics(y_validation, best_scores, threshold),
                    "feature_schema_sha256": sha256_file(schema_path),
                    "split_manifest_sha256": sha256_file(manifest_path),
                })
            if bad_epochs >= patience:
                break
    if best_state is None or best_scores is None:
        raise RuntimeError("Training ended without a best checkpoint")
    model.load_state_dict(best_state)
    best_threshold = select_f1_threshold(y_validation, best_scores)
    best_metrics = validation_metrics(y_validation, best_scores, best_threshold)
    _save_checkpoint(output_dir / "best_checkpoint.pt", {
        "model_state_dict": best_state, "config": config, "config_digest": config_digest,
        "best_epoch": best_epoch, "best_validation_metrics": best_metrics,
        "feature_schema_sha256": sha256_file(schema_path),
        "split_manifest_sha256": sha256_file(manifest_path),
    })
    _write_json(output_dir / "validation_metrics.json", {
        "split": {"name": "benchmark_v2_stratified", "seed": split_seed,
                  "train_nodes": len(train_ids), "validation_nodes": len(validation_ids),
                  "test_labels_parsed": False},
        "selected_epoch": best_epoch, "metrics": best_metrics,
        "train_class_counts": {str(label): count for label, count in sorted(train_counts.items())},
    })
    with (output_dir / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["nodeid", "isFraud_validation_only", "score", "prediction"])
        for node_id, label, score in zip(validation_ids, y_validation.tolist(), best_scores.tolist()):
            writer.writerow([node_id, label, format(float(score), ".10g"), int(score >= best_threshold)])
    _write_json(output_dir / "reproducibility_metadata.json", {
        "seed": seed, "torch": torch.__version__, "torch_geometric": __import__("torch_geometric").__version__,
        "numpy": np.__version__, "scikit_learn": sklearn.__version__, "python": sys.version.split()[0],
        "device": str(device), "cuda_version": torch.version.cuda,
        "feature_file_sha256": sha256_file(features_path),
        "transaction_file_sha256": sha256_file(transactions_path),
        "split_assignment_sha256": split_digest,
        "training_validation_label_sha256": sha256_json({"train": train_label_map, "validation": validation_label_map}),
        "test_labels_parsed": False,
        "determinism_note": "Seeds are fixed. CUDA scatter/reduction kernels may not be bitwise deterministic; record actual device/runtime.",
    })
    return {"config": config, "selected_epoch": best_epoch, "validation_metrics": best_metrics,
            "best_checkpoint": str(output_dir / "best_checkpoint.pt"), "output_dir": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=KAGGLE_BUNDLE_DIR / "split_manifest_kaggle.json")
    parser.add_argument("--schema", type=Path, default=KAGGLE_BUNDLE_DIR / "feature_schema_v2.json")
    parser.add_argument("--features", type=Path, default=KAGGLE_BUNDLE_DIR / "primary_account_features_v2.csv")
    parser.add_argument("--transactions", type=Path, default=KAGGLE_BUNDLE_DIR / "transactions.csv")
    parser.add_argument("--labels", type=Path, default=KAGGLE_BUNDLE_DIR / "train_validation_labels.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="balanced")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume from output-dir/latest_checkpoint.pt")
    args = parser.parse_args()
    result = run_training(
        manifest_path=args.manifest, schema_path=args.schema, features_path=args.features,
        transactions_path=args.transactions, labels_path=args.labels, output_dir=args.output_dir,
        hidden_channels=args.hidden_channels, dropout=args.dropout, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, epochs=args.epochs, patience=args.patience,
        class_weight=args.class_weight, seed=args.seed, device_name=args.device, resume=args.resume,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    print("Test target values were not parsed; no test predictions or metrics were generated.")


if __name__ == "__main__":
    main()
