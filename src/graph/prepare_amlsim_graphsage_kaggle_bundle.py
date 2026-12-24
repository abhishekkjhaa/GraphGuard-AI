"""Create a Kaggle upload bundle without test IDs/counts/targets or raw AMLSim files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from src.graph.train_amlsim_graphsage import (
    BENCHMARK_DIR,
    GRAPH_DIR,
    KAGGLE_BUNDLE_DIR,
    build_transaction_edge_index,
    load_allowed_split_ids,
    load_primary_features,
    load_train_validation_labels,
    sha256_file,
)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_kaggle_bundle(
    *,
    manifest_path: Path = BENCHMARK_DIR / "stratified_split_manifest_v2.json",
    schema_path: Path = BENCHMARK_DIR / "feature_schema_v2.json",
    features_path: Path = BENCHMARK_DIR / "primary_account_features_v2.csv",
    transactions_path: Path = GRAPH_DIR / "transactions.csv",
    labels_path: Path = GRAPH_DIR / "node_labels.csv",
    output_dir: Path = KAGGLE_BUNDLE_DIR,
) -> Path:
    """Build a new upload directory containing train/validation labels only."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing Kaggle bundle: {output_dir}")
    train_ids, validation_ids, seed, assignment_digest = load_allowed_split_ids(manifest_path)
    node_ids, _, _ = load_primary_features(schema_path, features_path)
    node_to_index = {node_id: index for index, node_id in enumerate(node_ids)}
    if (set(train_ids) | set(validation_ids)) - set(node_to_index):
        raise ValueError("The split references nodes missing from primary features")
    edge_index = build_transaction_edge_index(transactions_path, node_to_index)
    train_labels, validation_labels = load_train_validation_labels(labels_path, train_ids, validation_ids)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        copied = {
            "primary_account_features_v2.csv": features_path,
            "feature_schema_v2.json": schema_path,
            "transactions.csv": transactions_path,
        }
        for destination, source in copied.items():
            shutil.copyfile(source, stage / destination)

        safe_manifest = {
            "manifest_version": 2,
            "split_name": "v2_stratified_random_node_split",
            "seed": seed,
            "assignments_sha256": assignment_digest,
            "node_ids_by_split": {"train": train_ids, "validation": validation_ids},
            "manifest_projection": "train/validation only; test IDs and class counts intentionally omitted",
        }
        _write_json(stage / "split_manifest_kaggle.json", safe_manifest)

        labels_out = stage / "train_validation_labels.csv"
        with labels_out.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["nodeid", "isFraud"])
            writer.writerows((node_id, train_labels[node_id]) for node_id in train_ids)
            writer.writerows((node_id, validation_labels[node_id]) for node_id in validation_ids)

        bundle_files = [*copied.keys(), "split_manifest_kaggle.json", "train_validation_labels.csv"]
        bundle_manifest = {
            "bundle_version": 1,
            "dataset": "synthetic IBM AMLSim 20K_fanin200cycle200 sample",
            "task": "AMLSim benchmark v2 transductive node classification",
            "train_nodes": len(train_ids),
            "validation_nodes": len(validation_ids),
            "test_labels_included": False,
            "test_ids_or_class_counts_included": False,
            "primary_features": 19,
            "transaction_rows_preserved": int(edge_index.shape[1]),
            "files_sha256": {name: sha256_file(stage / name) for name in bundle_files},
        }
        _write_json(stage / "bundle_manifest.json", bundle_manifest)
        (stage / "README.md").write_text(
            "# GraphGuard AMLSim v2 GraphSAGE inputs\n\n"
            "This bundle contains synthetic AML transaction simulation data, not actual customer bank records. "
            "Create it as a private Kaggle Dataset for the GraphGuard project.\n\n"
            "Only train/validation `isFraud` values are included. Test labels, test IDs, and aggregate test-label counts are absent. "
            "The complete transaction graph and all 19 unlabeled primary account features are included for the static transductive benchmark.\n\n"
            "Excluded: original all-node `node_labels.csv`, `fraudStep`, experimental repetition features, source archive, GraphML copy, and model artifacts.\n",
            encoding="utf-8",
        )
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, output_dir)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BENCHMARK_DIR / "stratified_split_manifest_v2.json")
    parser.add_argument("--schema", type=Path, default=BENCHMARK_DIR / "feature_schema_v2.json")
    parser.add_argument("--features", type=Path, default=BENCHMARK_DIR / "primary_account_features_v2.csv")
    parser.add_argument("--transactions", type=Path, default=GRAPH_DIR / "transactions.csv")
    parser.add_argument("--labels", type=Path, default=GRAPH_DIR / "node_labels.csv")
    parser.add_argument("--output-dir", type=Path, default=KAGGLE_BUNDLE_DIR)
    args = parser.parse_args()
    path = build_kaggle_bundle(
        manifest_path=args.manifest, schema_path=args.schema, features_path=args.features,
        transactions_path=args.transactions, labels_path=args.labels, output_dir=args.output_dir,
    )
    print(f"Created Kaggle-safe GraphSAGE input bundle at {path}")
    print("Only train/validation target values were exported; no test labels were included.")


if __name__ == "__main__":
    main()
