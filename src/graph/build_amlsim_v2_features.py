"""Build v2 primary and separately quarantined AMLSim feature groups."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Mapping, Sequence

from build_amlsim_features import (
    DATA_DIR,
    FEATURE_AUDIT,
    FEATURES as ALL_V1_FEATURES,
    build_feature_rows,
    feature_schema as source_feature_schema,
    read_node_features,
    read_transactions,
    sha256_file,
    _write_bytes_idempotent,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "processed" / "amlsim" / "benchmark_v2"
V2_SCHEMA_VERSION = 2
EXPERIMENTAL_PROXY_FEATURES = (
    "repeated_in_pair_rows",
    "repeated_out_pair_rows",
    "exact_duplicate_in_rows",
    "exact_duplicate_out_rows",
)
PRIMARY_FEATURES = tuple(name for name in ALL_V1_FEATURES if name not in EXPERIMENTAL_PROXY_FEATURES)


def split_feature_groups(rows: Sequence[Mapping]) -> tuple[list[dict], list[dict]]:
    """Partition deterministic raw feature rows into primary and proxy groups."""
    primary: list[dict] = []
    experimental: list[dict] = []
    for row in rows:
        if "isFraud" in row or "fraudStep" in row:
            raise ValueError("Target/onset fields are forbidden in feature rows")
        primary_row = {"nodeid": row["nodeid"], **{name: row[name] for name in PRIMARY_FEATURES}}
        experimental_row = {"nodeid": row["nodeid"], **{name: row[name] for name in EXPERIMENTAL_PROXY_FEATURES}}
        primary.append(primary_row)
        experimental.append(experimental_row)
    return primary, experimental


def build_v2_feature_schema(data_dir: Path = DATA_DIR) -> dict:
    """Return per-feature definitions, access notes, and proxy review status."""
    previous = source_feature_schema()
    feature_definitions = []
    for entry in previous["features"]:
        name = entry["name"]
        group = "experimental_proxy_sensitivity" if name in EXPERIMENTAL_PROXY_FEATURES else "primary"
        definition = dict(entry)
        definition["feature_group"] = group
        if name in EXPERIMENTAL_PROXY_FEATURES:
            definition["proxy_review"] = (
                "Excluded from v2 primary inputs. Pretraining audit found this feature nonzero only among positive-labelled accounts in the inspected sample; this is a candidate simulator-label proxy, not proof of direct label derivation."
            )
        else:
            definition["proxy_review"] = (
                "No direct label derivation in feature code. Indirect simulator-pattern association remains possible because label provenance is unresolved."
            )
        feature_definitions.append(definition)
    return {
        "schema_version": V2_SCHEMA_VERSION,
        "dataset": previous["dataset"],
        "prediction_unit": previous["prediction_unit"],
        "task_scope": previous["task_scope"],
        "target": previous["target"],
        "join_key": previous["join_key"],
        "input_sources": previous["input_sources"],
        "excluded_input_fields": previous["excluded_input_fields"],
        "primary_feature_columns": list(PRIMARY_FEATURES),
        "experimental_proxy_sensitivity_columns": list(EXPERIMENTAL_PROXY_FEATURES),
        "primary_feature_count": len(PRIMARY_FEATURES),
        "experimental_feature_count": len(EXPERIMENTAL_PROXY_FEATURES),
        "features": feature_definitions,
        "feature_group_policy": (
            "The four repeated-pair/exact-duplicate columns are never included in the primary v2 feature CSV. "
            "They are emitted only in a separate experimental sensitivity CSV for later, explicitly labelled ablation."
        ),
        "availability": previous["availability"],
        "preprocessing": "No scaling, imputation, clipping, or learned transforms are fitted here. Any future learned preprocessing must be fitted on training rows only and applied unchanged to validation/test rows.",
        "isolate_policy": previous["isolate_policy"],
        "duplicate_policy": previous["duplicate_policy"],
        "label_semantics_limitation": previous["label_semantics_limitation"],
        "input_sha256": {
            "node_features.csv": sha256_file(data_dir / "node_features.csv"),
            "transactions.csv": sha256_file(data_dir / "transactions.csv"),
        },
    }


def _csv_bytes(rows: Sequence[Mapping], columns: Sequence[str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def build_v2_features(data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR) -> dict:
    """Build both v2 feature groups without reading any label file."""
    # The safe input contract deliberately excludes nodes.csv/node_labels.csv.
    node_rows = read_node_features(data_dir / "node_features.csv")
    transaction_rows = read_transactions(data_dir / "transactions.csv")
    all_rows = build_feature_rows(node_rows, transaction_rows)
    primary, experimental = split_feature_groups(all_rows)
    schema = build_v2_feature_schema(data_dir)
    _write_bytes_idempotent(
        output_dir / "primary_account_features_v2.csv",
        _csv_bytes(primary, ("nodeid", *PRIMARY_FEATURES)),
    )
    _write_bytes_idempotent(
        output_dir / "experimental_repetition_features_v2.csv",
        _csv_bytes(experimental, ("nodeid", *EXPERIMENTAL_PROXY_FEATURES)),
    )
    _write_bytes_idempotent(
        output_dir / "feature_schema_v2.json",
        (json.dumps(schema, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return {"rows": len(primary), "primary_features": len(PRIMARY_FEATURES), "experimental_features": len(EXPERIMENTAL_PROXY_FEATURES)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    result = build_v2_features(args.data_dir, args.output_dir)
    print(f"Built {result['rows']:,} rows; {result['primary_features']} primary + {result['experimental_features']} experimental features.")
    print("No labels were read and no model was trained.")


if __name__ == "__main__":
    main()
