"""Create deterministic AMLSim static-node split manifests; never train a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "amlsim" / "20K_fanin200cycle200"
OUTPUT_DIR = ROOT / "data" / "processed" / "amlsim" / "benchmark_v1"
RATIOS = {"train": 0.60, "validation": 0.20, "test": 0.20}
SPLIT_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_labels(path: Path) -> dict[str, int]:
    """Read account labels for stratification and later training-label masking."""
    labels: dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["nodeid", "isFraud"]:
            raise ValueError(f"Unexpected label schema: {reader.fieldnames}")
        for line, row in enumerate(reader, start=2):
            node_id, raw_label = row["nodeid"].strip(), row["isFraud"].strip()
            if not node_id or node_id in labels:
                raise ValueError(f"Empty or duplicate nodeid at label row {line}")
            if raw_label not in {"0", "1"}:
                raise ValueError(f"Invalid isFraud label at row {line}: {raw_label!r}")
            labels[node_id] = int(raw_label)
    if not labels:
        raise ValueError("No node labels were found")
    return labels


def _stable_order(node_ids: Iterable[str], seed: int) -> list[str]:
    """Order IDs by a version-independent seed-keyed digest."""
    return sorted(node_ids, key=lambda node_id: hashlib.sha256(f"{seed}\0{node_id}".encode("utf-8")).digest())


def _stratified_counts(size: int) -> dict[str, int]:
    raw = {name: size * ratio for name, ratio in RATIOS.items()}
    counts = {name: math.floor(value) for name, value in raw.items()}
    remainder = size - sum(counts.values())
    order = sorted(RATIOS, key=lambda name: (-(raw[name] - counts[name]), list(RATIOS).index(name)))
    for name in order[:remainder]:
        counts[name] += 1
    return counts


def make_stratified_assignments(labels: Mapping[str, int], seed: int = 42) -> dict[str, str]:
    """Create a deterministic node split with per-class largest-remainder quotas."""
    if set(labels.values()) - {0, 1}:
        raise ValueError("Labels must be binary integers 0/1")
    assignments: dict[str, str] = {}
    for label in (0, 1):
        members = _stable_order((node_id for node_id, value in labels.items() if value == label), seed)
        counts = _stratified_counts(len(members))
        start = 0
        for split_name in RATIOS:
            stop = start + counts[split_name]
            for node_id in members[start:stop]:
                assignments[node_id] = split_name
            start = stop
    validate_assignments(labels, assignments, stratified=True)
    return assignments


def validate_assignments(
    labels: Mapping[str, int], assignments: Mapping[str, str], *, stratified: bool = False
) -> dict[str, dict[str, int]]:
    """Check exclusive/exhaustive membership and return observed class counts."""
    if set(assignments) != set(labels):
        missing, extra = set(labels) - set(assignments), set(assignments) - set(labels)
        raise ValueError(f"Split coverage mismatch: missing={len(missing)}, extra={len(extra)}")
    if set(assignments.values()) - set(RATIOS):
        raise ValueError("Unexpected split name")
    counts = {split: Counter() for split in RATIOS}
    for node_id, split_name in assignments.items():
        counts[split_name][labels[node_id]] += 1
    observed = {
        split: {"total": sum(counts[split].values()), "negative": counts[split][0], "positive": counts[split][1]}
        for split in RATIOS
    }
    if sum(item["total"] for item in observed.values()) != len(labels):
        raise ValueError("Split counts are not collectively exhaustive")
    if stratified:
        for label in (0, 1):
            expected = _stratified_counts(sum(value == label for value in labels.values()))
            for split_name, expected_count in expected.items():
                actual_count = counts[split_name][label]
                if actual_count != expected_count:
                    raise ValueError(f"Class {label} count in {split_name} is {actual_count}; expected {expected_count}")
    return observed


def validate_node_id_lists(node_ids: Iterable[str], node_ids_by_split: Mapping[str, Sequence[str]]) -> None:
    """Validate serialized membership lists for overlap, omission, and duplicates."""
    expected = set(node_ids)
    if set(node_ids_by_split) != set(RATIOS):
        raise ValueError("Manifest must contain train, validation, and test lists")
    seen: set[str] = set()
    for split_name in RATIOS:
        members = list(node_ids_by_split[split_name])
        if len(members) != len(set(members)):
            raise ValueError(f"Duplicate node ID in {split_name} list")
        overlap = seen.intersection(members)
        if overlap:
            raise ValueError(f"Node IDs occur in multiple splits: {len(overlap)}")
        seen.update(members)
    if seen != expected:
        raise ValueError(f"Manifest ID coverage mismatch: missing={len(expected-seen)}, extra={len(seen-expected)}")


def mask_labels_for_training(
    labels: Mapping[str, int], assignments: Mapping[str, str]
) -> dict[str, int | None]:
    """Return labels visible to fitting: validation/test target values become None."""
    if set(labels) != set(assignments):
        raise ValueError("Label and split node IDs differ")
    return {node_id: labels[node_id] if assignments[node_id] == "train" else None for node_id in labels}


def read_transactions(path: Path) -> list[tuple[str, str]]:
    edges: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sourceNodeId", "targetNodeId", "value", "time"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected transaction schema: {reader.fieldnames}")
        for line, row in enumerate(reader, start=2):
            source, target = row["sourceNodeId"].strip(), row["targetNodeId"].strip()
            if not source or not target:
                raise ValueError(f"Missing endpoint at transaction row {line}")
            edges.append((source, target))
    return edges


def detect_communities(
    node_ids: Iterable[str], edges: Iterable[tuple[str, str]], seed: int = 42
) -> list[tuple[str, ...]]:
    """Detect communities using only unique undirected endpoint topology, never labels."""
    graph = nx.Graph()
    ids = sorted(set(node_ids))
    graph.add_nodes_from(ids)
    undirected_edges = sorted({tuple(sorted((source, target))) for source, target in edges})
    unknown = {node for edge in undirected_edges for node in edge} - set(ids)
    if unknown:
        raise ValueError(f"Transaction graph contains {len(unknown)} unknown endpoints")
    graph.add_edges_from(undirected_edges)
    if graph.number_of_edges() == 0:
        communities = [{node_id} for node_id in ids]
    else:
        communities = nx.community.louvain_communities(graph, weight=None, resolution=1.0, seed=seed)
    normalized = [tuple(sorted(community)) for community in communities]
    return sorted(normalized, key=lambda group: group[0])


def _group_assignment_score(
    candidate: str,
    group_size: int,
    group_positives: int,
    totals: Mapping[str, int],
    positives: Mapping[str, int],
    total_target: Mapping[str, float],
    positive_target: Mapping[str, float],
) -> float:
    score = 0.0
    for split_name in RATIOS:
        new_total = totals[split_name] + (group_size if split_name == candidate else 0)
        new_positive = positives[split_name] + (group_positives if split_name == candidate else 0)
        total_scale = max(total_target[split_name], 1.0)
        positive_scale = max(positive_target[split_name], 1.0)
        score += ((new_total - total_target[split_name]) / total_scale) ** 2
        score += ((new_positive - positive_target[split_name]) / positive_scale) ** 2
    return score


def make_community_assignments(
    labels: Mapping[str, int], communities: Sequence[Sequence[str]], seed: int = 42
) -> dict[str, str]:
    """Assign whole detected communities to splits, balancing labels only after detection."""
    normalized = [tuple(sorted(group)) for group in communities]
    flattened = [node_id for group in normalized for node_id in group]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(labels):
        raise ValueError("Communities must partition all labeled node IDs exactly once")
    if len(normalized) < len(RATIOS):
        raise ValueError("At least three communities are required for a community-held-out split")
    tie_order = {group: index for index, group in enumerate(_stable_order((g[0] for g in normalized), seed))}
    groups = sorted(
        normalized,
        key=lambda group: (-len(group), -sum(labels[node_id] for node_id in group), tie_order[group[0]]),
    )
    total_target = {name: len(labels) * ratio for name, ratio in RATIOS.items()}
    positive_total = sum(labels.values())
    positive_target = {name: positive_total * ratio for name, ratio in RATIOS.items()}
    totals = Counter()
    positives = Counter()
    assignments: dict[str, str] = {}
    # Seed all partitions with a whole group so none is accidentally empty.
    for split_name, group in zip(RATIOS, groups[:len(RATIOS)]):
        for node_id in group:
            assignments[node_id] = split_name
        totals[split_name] += len(group)
        positives[split_name] += sum(labels[node_id] for node_id in group)
    for group in groups[len(RATIOS):]:
        group_positive = sum(labels[node_id] for node_id in group)
        group_size = len(group)
        split_name = min(
            RATIOS,
            key=lambda candidate: (
                _group_assignment_score(candidate, group_size, group_positive, totals, positives, total_target, positive_target),
                list(RATIOS).index(candidate),
            ),
        )
        for node_id in group:
            assignments[node_id] = split_name
        totals[split_name] += group_size
        positives[split_name] += group_positive
    validate_assignments(labels, assignments)
    for community in normalized:
        if len({assignments[node_id] for node_id in community}) != 1:
            raise AssertionError("Community was divided across partitions")
    return assignments


def build_stratified_manifest(labels: Mapping[str, int], seed: int, input_hashes: Mapping[str, str]) -> dict:
    assignments = make_stratified_assignments(labels, seed)
    node_ids_by_split = {
        split_name: sorted(node_id for node_id, assigned in assignments.items() if assigned == split_name)
        for split_name in RATIOS
    }
    validate_node_id_lists(labels, node_ids_by_split)
    canonical_assignments = json.dumps(assignments, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "manifest_version": SPLIT_VERSION,
        "split_name": "stratified_random_node_split",
        "task": "static transductive account classification against provisional isFraud",
        "seed": seed,
        "ratios": RATIOS,
        "stratification": "per-class largest-remainder allocation; node order is seed-keyed SHA-256",
        "node_count": len(labels),
        "class_counts_by_split": validate_assignments(labels, assignments, stratified=True),
        "node_ids_by_split": node_ids_by_split,
        "assignments_sha256": hashlib.sha256(canonical_assignments).hexdigest(),
        "input_sha256": dict(input_hashes),
        "labels_are_not_serialized_per_node": True,
        "limitations": ["Provisional terminal isFraud labels", "Within-graph transductive split; not temporal or real-world generalization"],
    }


def build_community_manifest(
    labels: Mapping[str, int], edges: Sequence[tuple[str, str]], seed: int, input_hashes: Mapping[str, str]
) -> dict:
    communities = detect_communities(labels, edges, seed=seed)
    assignments = make_community_assignments(labels, communities, seed=seed)
    node_ids_by_split = {
        split_name: sorted(node_id for node_id, assigned in assignments.items() if assigned == split_name)
        for split_name in RATIOS
    }
    validate_node_id_lists(labels, node_ids_by_split)
    community_membership = [list(group) for group in communities]
    canonical_assignments = json.dumps(assignments, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "manifest_version": SPLIT_VERSION,
        "split_name": "label_blind_louvain_community_held_out_stress_test",
        "task": "static community-held-out account classification against provisional isFraud",
        "seed": seed,
        "ratios": RATIOS,
        "community_detection": {
            "algorithm": "NetworkX Louvain modularity, resolution=1.0",
            "label_blind": True,
            "input_graph": "simple undirected graph over unique observed endpoint pairs; all account nodes included; transaction multiplicity, value, and time ignored",
            "seed": seed,
            "networkx_version": nx.__version__,
            "community_count": len(communities),
            "community_membership": community_membership,
        },
        "group_allocation": "deterministic greedy balance of split sizes and positive counts after community detection; whole communities remain intact",
        "node_count": len(labels),
        "class_counts_by_split": validate_assignments(labels, assignments),
        "node_ids_by_split": node_ids_by_split,
        "assignments_sha256": hashlib.sha256(canonical_assignments).hexdigest(),
        "input_sha256": dict(input_hashes),
        "labels_are_not_serialized_per_node": True,
        "limitations": ["Community detection is label-blind; post-detection split balancing uses labels", "Community partitions may not correspond to AMLSim pattern IDs", "One graph only; not unseen-graph generalization"],
    }


def write_json_idempotent(path: Path, payload: Mapping) -> None:
    """Write a deterministic JSON file atomically; refuse to replace different content."""
    content = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") == content:
            return
        raise FileExistsError(f"Refusing to overwrite different existing manifest: {path}")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def create_manifests(data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR, seed: int = 42) -> tuple[dict, dict]:
    labels_path = data_dir / "node_labels.csv"
    transactions_path = data_dir / "transactions.csv"
    labels = read_labels(labels_path)
    edges = read_transactions(transactions_path)
    known = set(labels)
    unknown = {node_id for edge in edges for node_id in edge if node_id not in known}
    if unknown:
        raise ValueError(f"Transaction file contains {len(unknown)} unknown endpoint IDs")
    input_hashes = {labels_path.name: sha256_file(labels_path), transactions_path.name: sha256_file(transactions_path)}
    stratified = build_stratified_manifest(labels, seed, input_hashes)
    community = build_community_manifest(labels, edges, seed, input_hashes)
    write_json_idempotent(output_dir / "stratified_split_manifest_v1.json", stratified)
    write_json_idempotent(output_dir / "community_split_manifest_v1.json", community)
    return stratified, community


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stratified, community = create_manifests(args.data_dir, args.output_dir, args.seed)
    print(f"Stratified counts: {json.dumps(stratified['class_counts_by_split'], sort_keys=True)}")
    print(f"Community counts: {json.dumps(community['class_counts_by_split'], sort_keys=True)}")
    print(f"Louvain communities: {community['community_detection']['community_count']}")
    print("No model training was performed.")


if __name__ == "__main__":
    main()
