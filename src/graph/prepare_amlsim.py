"""Prepare the checked-in AMLSim 20K archive as a directed event multigraph.

This is data preparation only: no model is trained. The original archive is
read-only. Output paths are never overwritten; move/remove a prior derived
output yourself before intentionally rebuilding it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = ROOT / "data" / "raw" / "amlsim" / "sample" / "20K_fanin200cycle200.tgz"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "amlsim" / "20K_fanin200cycle200"
DEFAULT_REPORT = ROOT / "reports" / "amlsim_data_quality.md"
EXPECTED_ARCHIVE_SHA256 = "f187bc5784223cdee137ac603164f7183fd58f114090f39e2a12543b6bf48319"
ARCHIVE_ROOT = "20K_fanin200cycle200"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_copy(archive_path: Path, destination: Path) -> dict[str, str]:
    """Copy safe regular archive members into a new project-owned directory."""
    hashes: dict[str, str] = {}
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive.getmembers():
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe archive member path: {member.name}")
            if not name.parts or name.parts[0] != ARCHIVE_ROOT:
                raise ValueError(f"Unexpected archive member root: {member.name}")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported non-file archive member: {member.name}")
            relative = Path(*name.parts[1:])
            if not relative.parts:
                raise ValueError(f"Unexpected archive file at root: {member.name}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Could not read archive member: {member.name}")
            digest = hashlib.sha256()
            with source, target.open("xb") as output:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
            hashes[relative.as_posix()] = digest.hexdigest()
    return hashes


def prepare_graph(data_dir: Path) -> dict[str, Any]:
    nodes_path = data_dir / "nodes.csv"
    transactions_path = data_dir / "transactions.csv"
    metadata_path = data_dir / "metadata.txt"
    graph = nx.MultiDiGraph(dataset="IBM AMLSim 20K fan-in and cycle sample")
    graph.graph["time_semantics"] = "integer AMLSim simulation step; calendar mapping unverified"
    graph.graph["label_semantics"] = "provisional account target stored separately in node_labels.csv"
    graph.graph["fraudStep"] = "excluded from graph and model input schema"

    node_labels: Counter[str] = Counter()
    node_ids: set[str] = set()
    feature_count = 0
    with nodes_path.open("r", encoding="utf-8-sig", newline="") as source, \
            (data_dir / "node_features.csv").open("x", encoding="utf-8", newline="") as features_out, \
            (data_dir / "node_labels.csv").open("x", encoding="utf-8", newline="") as labels_out:
        reader = csv.DictReader(source)
        required = {"nodeid", "isFraud", "init_balance", "fraudStep"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected nodes.csv schema: {reader.fieldnames}")
        feature_writer = csv.writer(features_out)
        label_writer = csv.writer(labels_out)
        feature_writer.writerow(["nodeid", "init_balance"])
        label_writer.writerow(["nodeid", "isFraud"])
        for row_number, row in enumerate(reader, start=2):
            node_id = row["nodeid"].strip()
            label = row["isFraud"].strip()
            if not node_id:
                raise ValueError(f"Empty nodeid at nodes.csv row {row_number}")
            if node_id in node_ids:
                raise ValueError(f"Duplicate nodeid {node_id!r} at nodes.csv row {row_number}")
            if label not in {"0", "1"}:
                raise ValueError(f"Unsupported isFraud value {label!r} at nodes.csv row {row_number}")
            try:
                initial_balance = float(row["init_balance"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid init_balance at nodes.csv row {row_number}") from exc
            node_ids.add(node_id)
            node_labels[label] += 1
            feature_writer.writerow([node_id, format(initial_balance, ".12g")])
            label_writer.writerow([node_id, label])
            # Target is intentionally NOT attached to the graph node or feature row.
            graph.add_node(node_id, init_balance=initial_balance)
            feature_count += 1

    duplicate_rows = 0
    pair_counts: Counter[tuple[str, str]] = Counter()
    exact_rows: Counter[tuple[str, str, str, str]] = Counter()
    missing_endpoint_rows = 0
    missing_endpoint_ids: set[str] = set()
    self_loops = 0
    edge_count = 0
    time_min: int | None = None
    time_max: int | None = None
    value_min: float | None = None
    value_max: float | None = None
    with transactions_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"sourceNodeId", "targetNodeId", "value", "time"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected transactions.csv schema: {reader.fieldnames}")
        for row_number, row in enumerate(reader, start=1):
            source_id = row["sourceNodeId"].strip()
            target_id = row["targetNodeId"].strip()
            raw_value = row["value"].strip()
            raw_time = row["time"].strip()
            try:
                amount = float(raw_value)
                step = int(raw_time)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid value/time at transactions.csv data row {row_number}") from exc
            if source_id not in node_ids:
                missing_endpoint_ids.add(source_id)
                missing_endpoint_rows += 1
            if target_id not in node_ids:
                missing_endpoint_ids.add(target_id)
                missing_endpoint_rows += 1
            if source_id == target_id:
                self_loops += 1
            pair_counts[(source_id, target_id)] += 1
            exact_rows[(source_id, target_id, raw_value, raw_time)] += 1
            graph.add_edge(source_id, target_id, key=edge_count + 1,
                           transaction_row=edge_count + 1, value=amount, time=step)
            edge_count += 1
            time_min = step if time_min is None else min(time_min, step)
            time_max = step if time_max is None else max(time_max, step)
            value_min = amount if value_min is None else min(value_min, amount)
            value_max = amount if value_max is None else max(value_max, amount)
    duplicate_rows = sum(count - 1 for count in exact_rows.values() if count > 1)
    repeated_pair_rows = sum(count - 1 for count in pair_counts.values() if count > 1)
    repeated_pairs = sum(count > 1 for count in pair_counts.values())

    metadata_text = metadata_path.read_text(encoding="utf-8")
    node_meta = re.search(r"nodes:\s*([\d,]+)\s*\(([\d,]+)\s+fraud nodes\)", metadata_text)
    tx_meta = re.search(r"transactions:\s*([\d,]+)", metadata_text)
    pattern_meta = re.search(r"patterns:\s*(.+)", metadata_text)
    metadata_nodes = int(node_meta.group(1).replace(",", "")) if node_meta else None
    metadata_fraud = int(node_meta.group(2).replace(",", "")) if node_meta else None
    metadata_transactions = int(tx_meta.group(1).replace(",", "")) if tx_meta else None
    observed_fraud = int(node_labels["1"])
    isolated_nodes = sum(1 for node_id in node_ids if graph.degree(node_id) == 0)
    summary: dict[str, Any] = {
        "dataset": "IBM AMLSim 20K fan-in and cycle sample",
        "archive": DEFAULT_ARCHIVE.name,
        "archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "source_archive_preserved": True,
        "graph_type": "NetworkX MultiDiGraph; directed transaction events; repeated account pairs preserved",
        "nodes": {"observed": len(node_ids), "metadata": metadata_nodes, "duplicate_node_ids": 0,
                  "labels_isFraud": {"0": int(node_labels["0"]), "1": observed_fraud},
                  "positive_rate": observed_fraud / len(node_ids) if node_ids else None,
                  "metadata_fraud_nodes": metadata_fraud,
                  "metadata_label_count_difference": (observed_fraud - metadata_fraud) if metadata_fraud is not None else None,
                  "isolated_nodes": isolated_nodes},
        "transactions": {"observed": edge_count, "metadata": metadata_transactions,
                         "exact_duplicate_rows": duplicate_rows, "repeated_ordered_account_pairs": repeated_pairs,
                         "rows_beyond_first_for_repeated_pairs": repeated_pair_rows,
                         "self_loops": self_loops, "missing_endpoint_rows": missing_endpoint_rows,
                         "distinct_missing_endpoint_ids": len(missing_endpoint_ids),
                         "time_step_min": time_min, "time_step_max": time_max,
                         "value_min": value_min, "value_max": value_max},
        "patterns_metadata": pattern_meta.group(1).strip() if pattern_meta else None,
        "feature_schema": {"node_id": "nodeid", "node_features": ["init_balance"],
                           "target": "isFraud (provisional; separate from features)",
                           "edge_attributes": ["value", "time"], "excluded_from_features": ["fraudStep", "isFraud", "nodeid"],
                           "native_transaction_id": False,
                           "time_semantics": "relative integer simulation step; no calendar mapping established"},
        "label_semantics_status": "provisional; exact archive generator/configuration and SAR mapping unresolved",
    }
    nx.write_graphml(graph, data_dir / "graph.graphml", encoding="utf-8")
    (data_dir / "feature_schema.json").write_text(json.dumps(summary["feature_schema"], indent=2) + "\n", encoding="utf-8")
    return summary


def render_report(summary: dict[str, Any], extracted_hashes: dict[str, str]) -> str:
    n, t = summary["nodes"], summary["transactions"]
    discrepancy = n["metadata_label_count_difference"]
    return f"""# AMLSim prepared graph data quality report

Prepared from the original archive on 2026-12-23. The archive was read and copied; the original compressed file was not modified. No model was trained.

## Source and outputs

- Source: `data/raw/amlsim/sample/{summary['archive']}`
- Source SHA-256: `{summary['archive_sha256']}`
- Project-owned extracted copy: `data/processed/amlsim/20K_fanin200cycle200/`
- Graph: `data/processed/amlsim/20K_fanin200cycle200/graph.graphml` (NetworkX `MultiDiGraph`)
- Node feature table: `node_features.csv`; target table: `node_labels.csv`
- Provisional labels: `isFraud`; the target is separate from features.
- Pattern metadata: `{summary['patterns_metadata']}`

Extracted member hashes:

{chr(10).join(f'- `{name}`: `{digest}`' for name, digest in sorted(extracted_hashes.items()))}

## Validation results

| Check | Result |
| --- | ---: |
| Account rows / distinct node IDs | {n['observed']:,} / {n['observed']:,} |
| Duplicate node IDs | 0 |
| Transaction rows / graph edges | {t['observed']:,} / {t['observed']:,} |
| Exact duplicate transaction rows (`source,target,value,time`) | {t['exact_duplicate_rows']:,} |
| Repeated ordered account pairs | {t['repeated_ordered_account_pairs']:,} pairs; {t['rows_beyond_first_for_repeated_pairs']:,} rows after first |
| Self-loop transaction rows | {t['self_loops']:,} |
| Missing endpoint rows / distinct missing endpoint IDs | {t['missing_endpoint_rows']:,} / {t['distinct_missing_endpoint_ids']:,} |
| Isolated accounts | {n['isolated_nodes']:,} |
| Simulation step range | {t['time_step_min']}–{t['time_step_max']} |
| Transaction value range | {t['value_min']}–{t['value_max']} |
| `isFraud=0` account labels | {n['labels_isFraud']['0']:,} ({1-n['positive_rate']:.3%}) |
| `isFraud=1` account labels | {n['labels_isFraud']['1']:,} ({n['positive_rate']:.3%}) |

The output graph is directed and uses `sourceNodeId -> targetNodeId`. It preserves every transaction row as a keyed parallel edge, including repeated account pairs and self-loops. Edge attributes are numeric `value` and integer simulation-step `time`; `transaction_row` is a deterministic 1-based source-row locator, not an AMLSim transaction ID.

## Metadata discrepancy

`metadata.txt` declares {n['metadata_fraud_nodes']:,} fraud nodes, while `nodes.csv` contains {n['labels_isFraud']['1']:,} unique `isFraud=1` rows. The observed difference is **{discrepancy:+,}**. No label was changed and the metadata was preserved. This discrepancy remains unresolved; the CSV count is reported as observed data, not silently reconciled to metadata.

## Feature and label boundary

- Node feature: `init_balance` only.
- Target: `isFraud`, stored in `node_labels.csv`, separate from the feature table and absent from the NetworkX graph node attributes.
- Edge attributes: `value`, `time`.
- `fraudStep` remains in the preserved extracted source `nodes.csv` only. The preprocessing code does not read it; it is absent from the graph, `node_features.csv`, and `feature_schema.json`.
- Account IDs are graph keys, not model features. No native transaction ID is present.

`isFraud` is a provisional synthetic account target. Its exact relationship to current AMLSim SAR membership is not proven. `time` is an integer simulation step, not a calendar timestamp. The archive's generation config and calendar mapping are unavailable.

## Leakage-safe dataset specification (not trained)

Use snapshots only after the event-time target is resolved. Proposed rolling 30-step forecast windows are:

| Partition | Feature graph edges through | Target window |
| --- | ---: | ---: |
| Train | 59 | 60–89 |
| Validation | 89 | 90–119 |
| Test | 119 | 120–149 |

At each cutoff, features must use only edges and account data available on or before the cutoff. Define positive targets from verified first entry into an AMLSim positive pattern in the next window; do not infer onset from an undocumented field. Exclude `fraudStep` completely from inputs. Hold out future edges and labels from message passing, and fit preprocessing/model choices on train then validation only. If pattern-onset labels and account availability at cutoffs cannot be established, this temporal split is not yet executable and no temporal model result should be reported.

## Reproduction

From the project root, with Python and NetworkX already available (this script installs nothing):

```powershell
python src/graph/prepare_amlsim.py
```

The script verifies the original archive SHA-256, refuses to overwrite an existing dataset output or report, safely copies archive members, reconstructs the graph, validates counts/duplicates/loops/endpoints/labels, and writes outputs atomically. It does not train a model.
"""


def prepare(archive_path: Path, output_dir: Path, report_path: Path) -> dict[str, Any]:
    archive_path = archive_path.resolve()
    output_dir = output_dir.resolve()
    report_path = report_path.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset output: {output_dir}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {report_path}")
    actual_hash = sha256_file(archive_path)
    if archive_path.name == DEFAULT_ARCHIVE.name and actual_hash != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("Source archive SHA-256 does not match the previously inspected archive.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    stage: Path | None = Path(tempfile.mkdtemp(prefix=".amlsim-stage-", dir=output_dir.parent))
    report_tmp: Path | None = None
    try:
        assert stage is not None
        extracted_hashes = extract_copy(archive_path, stage)
        summary = prepare_graph(stage)
        summary["archive_sha256"] = actual_hash
        summary["extracted_member_sha256"] = extracted_hashes
        (stage / "quality_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        manifest = {"source_archive": str(archive_path), "source_archive_sha256": actual_hash,
                    "source_archive_preserved": True, "graph_type": "networkx.MultiDiGraph",
                    "input_rows_preserved_as_parallel_edges": True, "generated_by": "src/graph/prepare_amlsim.py",
                    "trained": False}
        (stage / "preparation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        report_tmp = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
        report_tmp.write_text(render_report(summary, extracted_hashes), encoding="utf-8")
        os.replace(stage, output_dir)
        stage = None  # Destination now owns the staged directory.
        os.replace(report_tmp, report_path)
        report_tmp = None
        return summary
    finally:
        if stage is not None and stage.exists() and stage.is_dir():
            shutil.rmtree(stage)
        if report_tmp is not None and report_tmp.exists():
            report_tmp.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    result = prepare(args.archive, args.output, args.report)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
