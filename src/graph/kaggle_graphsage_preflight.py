"""Notebook-ready check for a Kaggle CUDA runtime and sanitized AMLSim bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any

EXPECTED_FEATURES = 19
REQUIRED_FILES = (
    "primary_account_features_v2.csv",
    "feature_schema_v2.json",
    "transactions.csv",
    "split_manifest_kaggle.json",
    "train_validation_labels.csv",
    "bundle_manifest.json",
    "README.md",
)
HASHED_FILES = set(REQUIRED_FILES[:5])
DEFAULT_DATA_ROOT = Path("/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_edges(path: Path, node_ids: set[str]) -> dict[str, int]:
    edge_count = 0
    unique_pairs: set[tuple[str, str]] = set()
    self_loops = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sourceNodeId", "targetNodeId", "value", "time"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("transactions.csv is missing sourceNodeId,targetNodeId,value,time")
        for row_number, row in enumerate(reader, start=2):
            source = row["sourceNodeId"].strip()
            target = row["targetNodeId"].strip()
            if source not in node_ids or target not in node_ids:
                raise ValueError(f"Unknown transaction endpoint at row {row_number}")
            try:
                amount = float(row["value"])
                step = int(row["time"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid transaction value/time at row {row_number}") from exc
            if not math.isfinite(amount) or step < 0:
                raise ValueError(f"Invalid transaction value/time at row {row_number}")
            edge_count += 1
            unique_pairs.add((source, target))
            self_loops += int(source == target)
    if edge_count == 0:
        raise ValueError("transactions.csv contains no graph edges")
    return {
        "transaction_rows": edge_count,
        "unique_directed_pairs": len(unique_pairs),
        "repeated_edge_rows_preserved": edge_count - len(unique_pairs),
        "self_loop_rows": self_loops,
        "missing_endpoint_rows": 0,
    }


def check_bundle(data_root: Path) -> dict[str, Any]:
    """Validate bundle availability and that labels/manifests contain train+validation only."""
    missing = [name for name in REQUIRED_FILES if not (data_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Kaggle bundle is missing files: {missing}")
    actual_files = {path.name for path in data_root.iterdir() if path.is_file()}
    unexpected_files = actual_files - set(REQUIRED_FILES)
    if unexpected_files:
        raise ValueError(f"Unexpected Kaggle bundle files are not allowed: {sorted(unexpected_files)}")
    label_files = {path.name for path in data_root.glob("*label*.csv")}
    if label_files != {"train_validation_labels.csv"}:
        raise ValueError("Only train_validation_labels.csv may be present; original/test label files are forbidden")

    bundle_info = json.loads((data_root / "bundle_manifest.json").read_text(encoding="utf-8"))
    if bundle_info.get("bundle_version") != 1:
        raise ValueError("Unsupported Kaggle bundle manifest version")
    if bundle_info.get("test_labels_included") is not False or bundle_info.get("test_ids_or_class_counts_included") is not False:
        raise ValueError("Bundle manifest does not confirm test-label and test-membership exclusion")
    file_hashes = bundle_info.get("files_sha256", {})
    if set(file_hashes) != HASHED_FILES:
        raise ValueError("Bundle hashes do not enumerate the five core data files")
    for name, expected_hash in file_hashes.items():
        if _sha256(data_root / name) != expected_hash:
            raise ValueError(f"Bundle integrity hash mismatch for {name}")

    schema = json.loads((data_root / "feature_schema_v2.json").read_text(encoding="utf-8"))
    columns = list(schema["primary_feature_columns"])
    experimental = set(schema["experimental_proxy_sensitivity_columns"])
    if len(columns) != EXPECTED_FEATURES or len(set(columns)) != EXPECTED_FEATURES:
        raise ValueError("Feature schema must have exactly 19 unique primary columns")
    if set(columns) & (experimental | {"isFraud", "fraudStep", "nodeid"}):
        raise ValueError("Feature schema includes a target, ID, or experimental feature")
    feature_node_ids: set[str] = set()
    with (data_root / "primary_account_features_v2.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        feature_reader = csv.DictReader(stream)
        if feature_reader.fieldnames != ["nodeid", *columns]:
            raise ValueError("Feature CSV does not match the 19-feature schema")
        for row_number, row in enumerate(feature_reader, start=2):
            node_id = row["nodeid"].strip()
            if not node_id or node_id in feature_node_ids:
                raise ValueError(f"Empty or duplicate feature node ID at row {row_number}")
            try:
                values = [float(row[name]) for name in columns]
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Invalid primary feature at row {row_number}") from exc
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite primary feature at row {row_number}")
            feature_node_ids.add(node_id)
    node_count = len(feature_node_ids)

    manifest = json.loads((data_root / "split_manifest_kaggle.json").read_text(encoding="utf-8"))
    split_ids = manifest.get("node_ids_by_split", {})
    if manifest.get("manifest_version") != 2 or manifest.get("split_name") != "v2_stratified_random_node_split":
        raise ValueError("Expected v2 split manifest projection")
    if set(split_ids) != {"train", "validation"}:
        raise ValueError("Kaggle manifest must contain only train/validation memberships")
    if "class_counts_by_split" in manifest or "test" in manifest:
        raise ValueError("Kaggle manifest must not include test membership or label counts")
    allowed_ids = set(split_ids["train"]) | set(split_ids["validation"])
    if len(allowed_ids) != len(split_ids["train"]) + len(split_ids["validation"]):
        raise ValueError("Train and validation IDs overlap")
    if not allowed_ids.issubset(feature_node_ids):
        raise ValueError("Train/validation manifest IDs are missing from the feature table")

    label_ids: set[str] = set()
    with (data_root / "train_validation_labels.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["nodeid", "isFraud"]:
            raise ValueError("Safe label file must contain only nodeid,isFraud; fraudStep is forbidden")
        for row in reader:
            node_id = row["nodeid"].strip()
            if node_id in label_ids or row["isFraud"].strip() not in {"0", "1"}:
                raise ValueError("Duplicate ID or non-binary value in train_validation_labels.csv")
            label_ids.add(node_id)
    if label_ids != allowed_ids:
        raise ValueError("Safe label file must exactly match train+validation IDs and exclude all others")

    edge_report = _validate_edges(data_root / "transactions.csv", feature_node_ids)
    if int(bundle_info.get("primary_features", -1)) != EXPECTED_FEATURES:
        raise ValueError("Bundle manifest primary feature count does not match schema")
    if int(bundle_info.get("transaction_rows_preserved", -1)) != edge_report["transaction_rows"]:
        raise ValueError("Bundle manifest transaction row count does not match transactions.csv")
    if int(bundle_info.get("train_nodes", -1)) != len(split_ids["train"]) or int(bundle_info.get("validation_nodes", -1)) != len(split_ids["validation"]):
        raise ValueError("Bundle manifest split sizes do not match the safe split manifest")

    return {
        "data_root": str(data_root),
        "required_files": {name: (data_root / name).stat().st_size for name in REQUIRED_FILES},
        "required_file_count": len(REQUIRED_FILES),
        "feature_count": len(columns),
        "node_feature_rows": node_count,
        "train_nodes": len(split_ids["train"]),
        "validation_nodes": len(split_ids["validation"]),
        "label_rows": len(label_ids),
        "test_ids_or_labels_present": False,
        "fraudStep_present": False,
        "edge_integrity": edge_report,
    }


def check_runtime(data_root: Path, require_cuda: bool = True) -> dict[str, Any]:
    report: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_supported": (3, 10) <= sys.version_info[:2] < (3, 15),
        "require_cuda": require_cuda,
        "cuda_available": False,
        "gpu_devices": [],
        "pyg_compatible": False,
    }
    if not report["python_supported"]:
        raise RuntimeError("Use Python 3.10 through 3.14 for the documented PyG stack")
    try:
        import torch
        import torch_geometric
        from torch_geometric.nn import SAGEConv
    except ImportError as exc:
        raise RuntimeError("PyTorch and torch-geometric must be installed before preflight") from exc
    report["torch_version"] = str(torch.__version__)
    report["torch_cuda_build"] = torch.version.cuda
    report["torch_geometric_version"] = str(torch_geometric.__version__)
    report["cuda_available"] = bool(torch.cuda.is_available())
    if require_cuda and not report["cuda_available"]:
        raise RuntimeError("CUDA is unavailable. In Kaggle Notebook settings, select a GPU accelerator and restart the session.")
    if torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(device_index)
            report["gpu_devices"].append({
                "index": device_index,
                "name": props.name,
                "memory_bytes": int(props.total_memory),
                "memory_gib": round(props.total_memory / (1024 ** 3), 2),
            })
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    # Functional compatibility check for the exact operator used by this project.
    conv = SAGEConv(4, 8, aggr="mean").to(device)
    x = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    edge_index = torch.tensor([[0, 0, 1], [1, 1, 2]], dtype=torch.long, device=device)
    with torch.no_grad():
        output = conv(x, edge_index)
    if tuple(output.shape) != (3, 8) or not bool(torch.isfinite(output).all()):
        raise RuntimeError("PyG SAGEConv smoke operation returned an invalid result")
    report["pyg_compatible"] = True
    report["pyg_operator"] = "SAGEConv mean aggregation forward pass succeeded"
    report["device_used_for_operator_check"] = str(device)
    report["dataset"] = check_bundle(data_root)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("GRAPHGUARD_AMLSIM_V2_DIR", str(DEFAULT_DATA_ROOT))),
        help="Mounted Kaggle Dataset directory containing the safe GraphSAGE bundle",
    )
    parser.add_argument("--allow-cpu", action="store_true", help="Permit a CPU runtime for local preflight checks")
    args = parser.parse_args()
    report = check_runtime(args.data_root, require_cuda=not args.allow_cpu)
    report["status"] = "ready"
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
