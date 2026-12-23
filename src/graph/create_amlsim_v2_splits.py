"""Create v2 split manifests; after the primary manifest is written, labels are discarded."""
from __future__ import annotations

import argparse
from pathlib import Path

from create_amlsim_splits import (
    DATA_DIR,
    OUTPUT_DIR as V1_OUTPUT_DIR,
    build_community_manifest,
    build_stratified_manifest,
    mask_labels_for_training,
    read_labels,
    read_transactions,
    sha256_file,
    write_json_idempotent,
)

ROOT = Path(__file__).resolve().parents[2]
V2_OUTPUT_DIR = ROOT / "data" / "processed" / "amlsim" / "benchmark_v2"
V2_SEED = 2027


def make_v2_stratified_manifest(labels: dict[str, int], seed: int, input_hashes: dict[str, str]) -> dict:
    """Build the v2 primary node split manifest from labels at split-generation time."""
    manifest = build_stratified_manifest(labels, seed, input_hashes)
    manifest["manifest_version"] = 2
    manifest["split_name"] = "v2_stratified_random_node_split"
    manifest["test_label_policy"] = (
        "Labels are read only during deterministic stratified split generation to assign IDs and record aggregate counts. "
        "No per-node target values are stored. The generator performs no label read after this manifest is written."
    )
    manifest["feature_selection_or_preprocessing_used_test_labels"] = False
    manifest["hyperparameter_or_model_selection_used_test_labels"] = False
    return manifest


def make_v2_community_manifest(
    labels: dict[str, int], edges: list[tuple[str, str]], seed: int, input_hashes: dict[str, str]
) -> dict:
    """Create label-blind communities, then allocate whole groups for stress testing."""
    manifest = build_community_manifest(labels, edges, seed, input_hashes)
    manifest["manifest_version"] = 2
    manifest["split_name"] = "v2_community_grouped_label_holdout_stress_test"
    assignment = {node_id: split_name for split_name, ids in manifest["node_ids_by_split"].items() for node_id in ids}
    crossing_rows = sum(assignment[source] != assignment[target] for source, target in edges)
    crossing_pairs = len({(source, target) for source, target in edges if assignment[source] != assignment[target]})
    manifest["edge_disjoint"] = False
    manifest["cross_partition_transaction_rows"] = crossing_rows
    manifest["cross_partition_unique_ordered_pairs"] = crossing_pairs
    manifest["edge_policy"] = (
        "Not edge-disjoint. This manifest groups node labels by communities only; it does not mask cross-partition edges. "
        "Any future GNN stress test must predeclare whether shared unlabeled boundary edges are visible."
    )
    return manifest


def create_v2_manifests(
    data_dir: Path = DATA_DIR, output_dir: Path = V2_OUTPUT_DIR, seed: int = V2_SEED
) -> tuple[Path, Path]:
    """Generate community manifest first and primary stratified manifest last.

    Labels are loaded for split generation. Community balancing occurs before the
    primary test assignment is written. The primary manifest is the final output
    operation; after it is written, the in-memory label mapping is cleared and no
    target file or per-node target is read again by this function.
    """
    primary_path = output_dir / "stratified_split_manifest_v2.json"
    community_path = output_dir / "community_split_manifest_v2.json"
    if primary_path.exists():
        raise FileExistsError(
            f"The v2 primary holdout already exists at {primary_path}; refusing to reopen source labels. "
            "Use the existing manifest for ID-only checks and keep its test labels sealed."
        )
    label_path = data_dir / "node_labels.csv"
    transaction_path = data_dir / "transactions.csv"
    labels = read_labels(label_path)
    edges = read_transactions(transaction_path)
    input_hashes = {
        "node_labels.csv": sha256_file(label_path),
        "transactions.csv": sha256_file(transaction_path),
    }

    community = make_v2_community_manifest(labels, edges, seed, input_hashes)
    write_json_idempotent(community_path, community)

    primary = make_v2_stratified_manifest(labels, seed, input_hashes)
    write_json_idempotent(primary_path, primary)

    # No label access or model decisions occur after the primary manifest write.
    labels.clear()
    del labels
    edges.clear()
    del edges
    return primary_path, community_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=V2_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=V2_SEED)
    args = parser.parse_args()
    primary, community = create_v2_manifests(args.data_dir, args.output_dir, args.seed)
    print(f"Created {primary.name} and {community.name}.")
    print("After primary manifest generation, no test-label reads or model decisions were performed.")


if __name__ == "__main__":
    main()
