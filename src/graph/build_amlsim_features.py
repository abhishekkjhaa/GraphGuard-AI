"""Build leakage-audited terminal account features from prepared AMLSim inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "amlsim" / "20K_fanin200cycle200"
OUTPUT_DIR = ROOT / "data" / "processed" / "amlsim" / "benchmark_v1"
FEATURE_SCHEMA_VERSION = 1
FORBIDDEN_FEATURE_NAMES = {"isFraud", "fraudStep", "nodeid", "label", "target", "fraud_label"}
FEATURES = [
    "init_balance",
    "in_tx_count", "out_tx_count", "total_tx_count",
    "in_unique_counterparties", "out_unique_counterparties", "unique_counterparties",
    "in_value_sum", "out_value_sum", "in_value_mean", "out_value_mean", "net_inflow",
    "in_active_step_count", "out_active_step_count", "active_step_count",
    "first_seen_step", "last_seen_step", "reciprocal_counterparties", "self_loop_count",
    "repeated_in_pair_rows", "repeated_out_pair_rows",
    "exact_duplicate_in_rows", "exact_duplicate_out_rows",
]

FEATURE_AUDIT = {
    "init_balance": ("node attribute", "From prepared node_features.csv; available in terminal static sample; meaning remains simulator-specific."),
    "in_tx_count": ("terminal transaction history", "Count of transaction rows targeting the account in the complete observed graph."),
    "out_tx_count": ("terminal transaction history", "Count of transaction rows sourced by the account in the complete observed graph."),
    "total_tx_count": ("terminal transaction history", "In plus out event-row counts; self-loops contribute once to each side."),
    "in_unique_counterparties": ("terminal graph topology", "Distinct source accounts with a transaction to the account."),
    "out_unique_counterparties": ("terminal graph topology", "Distinct target accounts receiving a transaction from the account."),
    "unique_counterparties": ("terminal graph topology", "Distinct union of incoming and outgoing counterparties, excluding self."),
    "in_value_sum": ("terminal transaction history", "Sum of numeric values on incoming rows; zero for no incoming rows."),
    "out_value_sum": ("terminal transaction history", "Sum of numeric values on outgoing rows; zero for no outgoing rows."),
    "in_value_mean": ("terminal transaction history", "Mean incoming value; zero when there are no incoming rows."),
    "out_value_mean": ("terminal transaction history", "Mean outgoing value; zero when there are no outgoing rows."),
    "net_inflow": ("terminal transaction history", "Incoming value sum minus outgoing value sum; zero for isolates."),
    "in_active_step_count": ("terminal transaction history", "Number of distinct relative simulation steps with incoming rows; steps have no calendar mapping."),
    "out_active_step_count": ("terminal transaction history", "Number of distinct relative simulation steps with outgoing rows; steps have no calendar mapping."),
    "active_step_count": ("terminal transaction history", "Number of distinct relative steps with any incident row; terminal history only."),
    "first_seen_step": ("terminal transaction history", "Minimum incident transaction step; -1 for isolates; not a calendar date or onset label."),
    "last_seen_step": ("terminal transaction history", "Maximum incident transaction step; -1 for isolates; terminal-history feature only."),
    "reciprocal_counterparties": ("terminal graph topology", "Count of distinct counterparties with at least one edge in each direction."),
    "self_loop_count": ("terminal transaction history", "Number of source=target transaction rows for the account."),
    "repeated_in_pair_rows": ("terminal transaction history", "Incoming rows beyond the first row for each ordered source-target pair."),
    "repeated_out_pair_rows": ("terminal transaction history", "Outgoing rows beyond the first row for each ordered source-target pair."),
    "exact_duplicate_in_rows": ("terminal transaction history", "Incoming rows beyond the first occurrence of the typed source-target-value-time signature."),
    "exact_duplicate_out_rows": ("terminal transaction history", "Outgoing rows beyond the first occurrence of the typed source-target-value-time signature."),
}


def _finite_number(raw: str, field: str, row_number: int) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field} at row {row_number}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {field} at row {row_number}")
    return value


def read_node_features(path: Path) -> list[dict[str, str]]:
    """Read the safe feature source; rejects target or fraudStep columns."""
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["nodeid", "init_balance"]:
            raise ValueError(f"Node feature input must contain only nodeid/init_balance, got {reader.fieldnames}")
        for row in reader:
            rows.append(row)
    return rows


def read_transactions(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = ["sourceNodeId", "targetNodeId", "value", "time"]
        if reader.fieldnames is None or not set(required).issubset(reader.fieldnames):
            raise ValueError(f"Transaction schema missing required fields: {reader.fieldnames}")
        for row in reader:
            rows.append(row)
    return rows


def build_feature_rows(
    node_features: Sequence[Mapping[str, str]], transactions: Iterable[Mapping[str, str]]
) -> list[dict[str, int | float | str]]:
    """Build per-account features without accepting labels or fraudStep as inputs.

    All edge-derived features describe the complete terminal graph in this static
    benchmark. They must not be reused as point-in-time or early-warning features.
    """
    balances: dict[str, float] = {}
    for row_number, row in enumerate(node_features, start=2):
        if set(row) != {"nodeid", "init_balance"}:
            raise ValueError(f"Node feature input must contain only nodeid/init_balance; unsupported field at row {row_number}")
        node_id = str(row["nodeid"]).strip()
        if not node_id or node_id in balances:
            raise ValueError(f"Empty or duplicate nodeid at node-feature row {row_number}")
        balances[node_id] = _finite_number(str(row["init_balance"]), "init_balance", row_number)
    if not balances:
        raise ValueError("No node features were supplied")

    counters: dict[str, Counter] = defaultdict(Counter)
    in_neighbors: dict[str, set[str]] = defaultdict(set)
    out_neighbors: dict[str, set[str]] = defaultdict(set)
    in_steps: dict[str, set[int]] = defaultdict(set)
    out_steps: dict[str, set[int]] = defaultdict(set)
    incident_steps: dict[str, set[int]] = defaultdict(set)
    incoming_sum: Counter[str] = Counter()
    outgoing_sum: Counter[str] = Counter()
    incoming_value_count: Counter[str] = Counter()
    outgoing_value_count: Counter[str] = Counter()
    first_step: dict[str, int] = {}
    last_step: dict[str, int] = {}
    pair_seen: Counter[tuple[str, str]] = Counter()
    exact_seen: Counter[tuple[str, str, str, str]] = Counter()

    for row_number, row in enumerate(transactions, start=2):
        source, target = str(row["sourceNodeId"]).strip(), str(row["targetNodeId"]).strip()
        if source not in balances or target not in balances:
            raise ValueError(f"Unknown transaction endpoint at transaction row {row_number}")
        raw_value, raw_time = str(row["value"]).strip(), str(row["time"]).strip()
        value = _finite_number(raw_value, "value", row_number)
        try:
            step = int(raw_time)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid integer simulation time at transaction row {row_number}") from exc
        if str(step) != raw_time:
            raise ValueError(f"Simulation time must be an integer at transaction row {row_number}")

        counters[source]["out_tx_count"] += 1
        counters[target]["in_tx_count"] += 1
        outgoing_sum[source] += value
        incoming_sum[target] += value
        outgoing_value_count[source] += 1
        incoming_value_count[target] += 1
        if source != target:
            out_neighbors[source].add(target)
            in_neighbors[target].add(source)
        else:
            counters[source]["self_loop_count"] += 1
        out_steps[source].add(step)
        in_steps[target].add(step)
        incident_steps[source].add(step)
        incident_steps[target].add(step)
        for node_id in {source, target}:
            first_step[node_id] = min(first_step.get(node_id, step), step)
            last_step[node_id] = max(last_step.get(node_id, step), step)

        pair_seen[(source, target)] += 1
        if pair_seen[(source, target)] > 1:
            counters[source]["repeated_out_pair_rows"] += 1
            counters[target]["repeated_in_pair_rows"] += 1
        signature = (source, target, raw_value, raw_time)
        exact_seen[signature] += 1
        if exact_seen[signature] > 1:
            counters[source]["exact_duplicate_out_rows"] += 1
            counters[target]["exact_duplicate_in_rows"] += 1

    result: list[dict[str, int | float | str]] = []
    for node_id in sorted(balances):
        in_nb, out_nb = in_neighbors[node_id], out_neighbors[node_id]
        in_count, out_count = counters[node_id]["in_tx_count"], counters[node_id]["out_tx_count"]
        row: dict[str, int | float | str] = {
            "nodeid": node_id,
            "init_balance": balances[node_id],
            "in_tx_count": in_count,
            "out_tx_count": out_count,
            "total_tx_count": in_count + out_count,
            "in_unique_counterparties": len(in_nb),
            "out_unique_counterparties": len(out_nb),
            "unique_counterparties": len(in_nb | out_nb),
            "in_value_sum": incoming_sum[node_id],
            "out_value_sum": outgoing_sum[node_id],
            "in_value_mean": incoming_sum[node_id] / incoming_value_count[node_id] if incoming_value_count[node_id] else 0.0,
            "out_value_mean": outgoing_sum[node_id] / outgoing_value_count[node_id] if outgoing_value_count[node_id] else 0.0,
            "net_inflow": incoming_sum[node_id] - outgoing_sum[node_id],
            "in_active_step_count": len(in_steps[node_id]),
            "out_active_step_count": len(out_steps[node_id]),
            "active_step_count": len(incident_steps[node_id]),
            "first_seen_step": first_step.get(node_id, -1),
            "last_seen_step": last_step.get(node_id, -1),
            "reciprocal_counterparties": len(in_nb & out_nb),
            **{name: counters[node_id][name] for name in (
                "self_loop_count", "repeated_in_pair_rows", "repeated_out_pair_rows",
                "exact_duplicate_in_rows", "exact_duplicate_out_rows",
            )},
        }
        if set(row) - {"nodeid"} != set(FEATURES):
            raise AssertionError("Feature implementation and feature schema differ")
        if not all(math.isfinite(float(row[name])) for name in FEATURES):
            raise ValueError(f"Non-finite feature generated for node {node_id}")
        result.append(row)
    return result


def feature_schema() -> dict:
    if set(FEATURE_AUDIT) != set(FEATURES):
        raise AssertionError("Feature audit must document every feature")
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "dataset": "IBM AMLSim 20K fan-in and cycle sample",
        "prediction_unit": "account/node",
        "task_scope": "terminal static transductive benchmark only; not point-in-time prediction",
        "target": {"column": "isFraud", "role": "provisional target only; never emitted in feature rows"},
        "join_key": {"column": "nodeid", "role": "identifier for joining rows; never a model feature"},
        "input_sources": ["prepared node_features.csv (nodeid, init_balance only)", "prepared transactions.csv (sourceNodeId, targetNodeId, value, time)"],
        "excluded_input_fields": ["fraudStep", "isFraud", "nodeid as predictor", "metadata label counts", "unavailable AMLSim pattern membership"],
        "availability": "init_balance is present as a prepared node attribute; all other features use the complete terminal transaction graph, including edges from all observed relative steps. They are available only for the static terminal benchmark. Simulation steps are not mapped to calendar time.",
        "features": [
            {"name": name, "source": FEATURE_AUDIT[name][0], "calculation_and_availability": FEATURE_AUDIT[name][1], "target_derived": False, "uses_future_relative_to_terminal_snapshot": False}
            for name in FEATURES
        ],
        "preprocessing": "Raw deterministic aggregates only. Any learned imputation, transformation, clipping, or scaling must be fitted on training nodes and applied unchanged to validation/test nodes.",
        "isolate_policy": "Counts/sums/means and topology features are 0; first_seen_step and last_seen_step are -1.",
        "duplicate_policy": "Observed parallel rows are retained. Pair-repeat and exact-duplicate features count rows beyond the first. Exact signatures use raw value/time text to match source-row duplicate auditing.",
        "label_semantics_limitation": "isFraud remains provisional; static benchmark scores cannot establish real-world AML detection ability.",
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_bytes_idempotent(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == content:
            return
        raise FileExistsError(f"Refusing to overwrite different existing feature artifact: {path}")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def write_feature_artifacts(rows: Sequence[Mapping], output_dir: Path = OUTPUT_DIR, data_dir: Path = DATA_DIR) -> None:
    fields = ["nodeid", *FEATURES]
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    feature_csv = buffer.getvalue().encode("utf-8")
    schema = feature_schema()
    schema["input_sha256"] = {
        "node_features.csv": sha256_file(data_dir / "node_features.csv"),
        "transactions.csv": sha256_file(data_dir / "transactions.csv"),
    }
    schema_json = (json.dumps(schema, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _write_bytes_idempotent(output_dir / "account_features_v1.csv", feature_csv)
    _write_bytes_idempotent(output_dir / "feature_schema_v1.json", schema_json)


def build_from_directory(data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR) -> list[dict]:
    # Deliberately never opens nodes.csv or node_labels.csv.
    features = read_node_features(data_dir / "node_features.csv")
    transactions = read_transactions(data_dir / "transactions.csv")
    rows = build_feature_rows(features, transactions)
    write_feature_artifacts(rows, output_dir=output_dir, data_dir=data_dir)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    rows = build_from_directory(args.data_dir, args.output_dir)
    print(f"Wrote {len(rows):,} account feature rows with {len(FEATURES)} input features.")
    print("Target labels and fraudStep were not read; no model training was performed.")


if __name__ == "__main__":
    main()
