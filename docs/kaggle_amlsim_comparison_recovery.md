# Kaggle rerun and export for AMLSim MLP vs GraphSAGE

This procedure recovers missing validation predictions and checkpoints by rerunning the existing comparison. The rerun uses the current comparison script, fixed seed `2027`, the existing v2 safe bundle split (`4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2`), and the script's unchanged settings: 19 primary features, MLP width 48, GraphSAGE width 16, dropout 0.1, Adam learning rate 0.001, weight decay 0.0001, balanced BCE loss, maximum 30 epochs, patience 10, validation AP/ROC-AUC checkpoint selection, and validation F1 threshold selection.

The new output is explicitly named as a **rerun**. Its metrics may differ from the recovered original aggregate results because CUDA reductions can be nondeterministic. Keep the recovered original summary/log/config contents separately; do not overwrite or relabel them as these rerun outputs. The separate 3-epoch GraphSAGE smoke test is not used here.

The original output tree written by the runner is directly ingestible: `comparison.json`, `comparison.csv`, and the `self_only_mlp/` and `graphsage/` subdirectories are written at the output root. The importer matches these exact ZIP member paths; this direct-root case is covered by `test_accepts_exact_runner_output_tree_at_zip_root` in the focused test suite.

## Notebook cells, in order

### Cell 1 — repository and run paths

```python
from pathlib import Path
import os
import subprocess
import sys

REPO_DIR = Path("/kaggle/working/GraphGuard-AI")
if not REPO_DIR.exists():
    subprocess.run(
        ["git", "clone", "--branch", "main", "https://github.com/abhishekkjhaa/GraphGuard-AI.git", str(REPO_DIR)],
        check=True,
    )

SCRIPT = REPO_DIR / "src/graph/compare_amlsim_self_only_vs_graphsage.py"
PREFLIGHT = REPO_DIR / "src/graph/kaggle_graphsage_preflight.py"
assert SCRIPT.is_file() and PREFLIGHT.is_file(), "Checkout must include the existing comparison and preflight scripts."
CODE_COMMIT = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True).strip()

DATA_ROOT = Path("/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe")
RUN_DIR = Path("/kaggle/working/graphguard_amlsim_v2_self_vs_graphsage_seed2027_recovery_rerun")
ZIP_PATH = Path("/kaggle/working/graphguard_amlsim_v2_self_vs_graphsage_seed2027_recovery_rerun.zip")
EXPECTED_SPLIT_SHA256 = "4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2"

assert DATA_ROOT.is_dir(), f"Safe AMLSim bundle not mounted: {DATA_ROOT}"
assert not RUN_DIR.exists(), f"Choose a new output directory; refusing to overwrite {RUN_DIR}"
assert not ZIP_PATH.exists(), f"Choose a new ZIP path; refusing to overwrite {ZIP_PATH}"
print("Code commit:", CODE_COMMIT)
print("Rerun output:", RUN_DIR)
```

### Cell 2 — safe-bundle and CUDA preflight

```python
import json
import inspect

env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
subprocess.run(
    [sys.executable, "-m", "src.graph.kaggle_graphsage_preflight", "--data-root", str(DATA_ROOT)],
    cwd=REPO_DIR,
    env=env,
    check=True,
)

split_manifest = json.loads((DATA_ROOT / "split_manifest_kaggle.json").read_text())
assert split_manifest["manifest_version"] == 2
assert split_manifest["seed"] == 2027
assert split_manifest["assignments_sha256"] == EXPECTED_SPLIT_SHA256
assert set(split_manifest["node_ids_by_split"]) == {"train", "validation"}, \
    "Safe manifest must expose only train and validation membership."

bundle_manifest = json.loads((DATA_ROOT / "bundle_manifest.json").read_text())
assert bundle_manifest["test_labels_included"] is False
assert bundle_manifest["test_ids_or_class_counts_included"] is False
assert (DATA_ROOT / "train_validation_labels.csv").read_text(encoding="utf-8-sig").splitlines()[0] == "nodeid,isFraud"

sys.path.insert(0, str(REPO_DIR))
from src.graph import compare_amlsim_self_only_vs_graphsage as experiment

assert experiment.SEED == 2027
assert experiment.MAX_EPOCHS == 30 and experiment.PATIENCE == 10
assert experiment.GRAPH_HIDDEN_CHANNELS == 16 and experiment.MLP_HIDDEN_CHANNELS == 48
assert experiment.DROPOUT == 0.1
assert experiment.LEARNING_RATE == 1e-3 and experiment.WEIGHT_DECAY == 1e-4
assert experiment.CLASS_WEIGHT == "balanced"
from src.graph.train_amlsim_graphsage import run_training as run_graphsage_training
for train_function in (experiment.run_mlp_training, run_graphsage_training):
    source = inspect.getsource(train_function)
    assert "torch.optim.Adam" in source
    assert "BCEWithLogitsLoss" in source
print("Preflight passed. Test membership is absent from the safe manifest; test labels are absent from the bundle.")
```

### Cell 3 — run the unchanged comparison

```python
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
subprocess.run(
    [
        sys.executable, "-m", "src.graph.compare_amlsim_self_only_vs_graphsage",
        "--data-root", str(DATA_ROOT),
        "--output-dir", str(RUN_DIR),
        "--device", "cuda",
        "--seed", "2027",
        "--epochs", "30",
        "--patience", "10",
    ],
    cwd=REPO_DIR,
    env=env,
    check=True,
)
```

### Cell 4 — verify run boundary and the 12 export files

```python
import csv

EXPECTED = [
    "comparison.json",
    "comparison.csv",
    "self_only_mlp/run_config.json",
    "self_only_mlp/training_log.jsonl",
    "self_only_mlp/validation_metrics.json",
    "self_only_mlp/validation_predictions.csv",
    "self_only_mlp/best_checkpoint.pt",
    "graphsage/run_config.json",
    "graphsage/training_log.jsonl",
    "graphsage/validation_metrics.json",
    "graphsage/validation_predictions.csv",
    "graphsage/best_checkpoint.pt",
]

comparison = json.loads((RUN_DIR / "comparison.json").read_text())
assert comparison["shared_settings"]["seed"] == 2027
assert comparison["shared_settings"]["split_assignments_sha256"] == EXPECTED_SPLIT_SHA256
assert comparison["shared_settings"]["test_split_membership_accessed"] is False
assert comparison["shared_settings"]["test_labels_parsed"] is False
assert {row["model"] for row in comparison["results"]} == {"self_only_mlp", "graphsage"}

schema = json.loads((DATA_ROOT / "feature_schema_v2.json").read_text())
expected_features = schema["primary_feature_columns"]
assert len(expected_features) == 19
expected_validation_ids = split_manifest["node_ids_by_split"]["validation"]
assert len(expected_validation_ids) == 4000
prediction_rows_by_model = {}
for model in ("self_only_mlp", "graphsage"):
    config = json.loads((RUN_DIR / model / "run_config.json").read_text())
    metrics = json.loads((RUN_DIR / model / "validation_metrics.json").read_text())
    metadata = json.loads((RUN_DIR / model / "reproducibility_metadata.json").read_text())
    assert config["seed"] == 2027
    assert config["split_assignments_sha256"] == EXPECTED_SPLIT_SHA256
    assert config["feature_count"] == 19 and config["feature_names"] == expected_features
    assert config.get("test_split_membership_accessed", False) is False
    assert config.get("test_labels_parsed", False) is False
    assert metrics["split"].get("test_labels_parsed", False) is False
    assert metadata.get("test_labels_parsed", False) is False
    assert config["dropout"] == 0.1
    assert config["learning_rate"] == 0.001 and config["weight_decay"] == 0.0001
    assert config["class_weight"] == "balanced"
    assert config["epochs"] == 30 and config["patience"] == 10
    if model == "self_only_mlp":
        assert config["architecture"] == "two-hidden-layer self-only MLP; no graph message passing"
        assert config["hidden_channels"] == 48
    else:
        assert config["architecture"] == "two-layer directional mean GraphSAGE"
        assert config["hidden_channels"] == 16
    with (RUN_DIR / model / "validation_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["nodeid", "isFraud_validation_only", "score", "prediction"]
        prediction_rows_by_model[model] = list(reader)

mlp_rows = prediction_rows_by_model["self_only_mlp"]
sage_rows = prediction_rows_by_model["graphsage"]
assert len(mlp_rows) == len(sage_rows) == 4000
assert [row["nodeid"] for row in mlp_rows] == expected_validation_ids
assert [row["nodeid"] for row in sage_rows] == expected_validation_ids
assert [row["isFraud_validation_only"] for row in mlp_rows] == \
       [row["isFraud_validation_only"] for row in sage_rows]

shared = comparison["shared_settings"]
assert shared["feature_names"] == expected_features
assert shared["dropout"] == 0.1 and shared["learning_rate"] == 0.001
assert shared["weight_decay"] == 0.0001 and shared["class_weight"] == "balanced"
assert shared["epochs_max"] == 30 and shared["patience"] == 10

assert all((RUN_DIR / rel).is_file() for rel in EXPECTED)
print("Both models have the same 4,000 validation IDs and labels; split, features, and effective settings verified.")
print("Test membership and labels remain unavailable; original summaries and smoke-test artifacts were not used.")
```

### Cell 5 — write a ZIP containing exactly the 12 allowlisted files

```python
import hashlib
import zipfile

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

with zipfile.ZipFile(ZIP_PATH, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for relative_name in EXPECTED:
        archive.write(RUN_DIR / relative_name, arcname=relative_name)

print("Created:", ZIP_PATH)
```

### Cell 6 — verify ZIP membership, integrity, and SHA-256 hashes

```python
assert ZIP_PATH.is_file() and ZIP_PATH.stat().st_size > 0
with zipfile.ZipFile(ZIP_PATH, "r") as archive:
    names = archive.namelist()
    assert len(names) == len(EXPECTED) and set(names) == set(EXPECTED)
    assert archive.testzip() is None, "ZIP CRC verification failed."
    assert not any("test" in name.lower() for name in names)
    for relative_name in EXPECTED:
        source_hash = hashlib.sha256((RUN_DIR / relative_name).read_bytes()).hexdigest()
        archived_hash = sha256_bytes(archive.read(relative_name))
        assert source_hash == archived_hash, f"SHA-256 mismatch: {relative_name}"
        print(f"{source_hash}  {relative_name}")

zip_hash = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
print("ZIP:", ZIP_PATH, "bytes:", ZIP_PATH.stat().st_size)
print("ZIP SHA-256:", zip_hash)
print("Contents:")
for name in names:
    print(" ", name)
```

Download `ZIP_PATH` through Kaggle's output panel. The ZIP member names are the exact script output paths, so the project importer can ingest it directly with no wrapper folder. The original recovered aggregate results remain distinct from this newly executed rerun, and the separate 3-epoch GraphSAGE smoke-test folder is never referenced by these cells.
