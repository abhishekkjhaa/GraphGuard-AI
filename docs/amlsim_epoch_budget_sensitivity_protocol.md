# AMLSim v2 60-epoch budget sensitivity: MLP vs GraphSAGE

## Purpose and relationship to the original run

This is a separately named sensitivity experiment motivated by the recovered validation curves: MLP AP was still improving at epoch 30, while GraphSAGE AP peaked at epoch 17 and its existing patience rule stopped it at epoch 27. It reuses the current comparison runner and both unchanged training loops. The only experiment setting changed is the shared maximum epoch budget, from 30 to 60. The original comparison artifacts and the separate three-epoch smoke-test artifacts remain untouched and are not inputs.

The experiment name is `amlsim_v2_mlp_vs_graphsage_epoch_budget_sensitivity_60`; the default output directory is `/kaggle/working/graphguard_amlsim_v2_self_vs_graphsage_epoch_budget_sensitivity_seed2027`. Both are distinct from the baseline output location. The runner refuses to overwrite an existing output directory.

## Controlled settings

- Dataset: existing safe Kaggle AMLSim v2 bundle; no regeneration or upload changes.
- Split: existing stratified train/validation split, seed 2027, assignment SHA-256 `4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2`.
- Predictors: same 19 approved primary features; no experimental repetition features, `isFraud`, or `fraudStep` as input.
- Architectures: two-hidden-layer self-only MLP (width 48) and two-layer directional GraphSAGE (width 16), unchanged.
- Optimizer and loss: Adam, learning rate 0.001, weight decay 0.0001, balanced BCE-with-logits loss from training labels.
- Dropout: 0.1. Feature normalization remains fitted using training nodes only.
- Seed: 2027. Maximum: 60 epochs for both. Patience: 10 for both.
- Selection: preserve the current lexicographic validation AP then ROC-AUC checkpoint rule. Preserve the current validation F1 threshold rule. No thresholds or other hyperparameters are tuned.
- Data boundary: the safe bundle exposes only train/validation manifest membership and train/validation target rows. Test membership and test targets are unavailable to the runner.

Each epoch is written to the model's `training_log.jsonl`, including training loss, validation PR-AUC and validation ROC-AUC. A separate `epoch_budget_sensitivity_summary.json` records best PR-AUC and best ROC-AUC epoch(s) separately, plus the checkpoint epoch selected by the existing rule and its F1-selected validation threshold. The diagnostic best-metric epochs do not change checkpoint selection.

## Kaggle preflight and execution

Use the existing safe Kaggle bundle and the CUDA-enabled Kaggle environment. Do not install or replace PyTorch. The sensitivity runner and the compatible comparison runner must both be present in the Kaggle checkout. The sensitivity runner is uncommitted in the local project, so a normal clone of `origin/main` will not contain it yet. Transfer the reviewed files or use a checkout that contains them. Cell 1 stops before any experiment work if required files are missing.

Run these notebook cells in order. Cells 1–3 only configure paths and check imports/preflight; Cell 4 starts training and should be run only after those checks pass.

### Cell 1 — set the repository root and working directory

```python
from pathlib import Path
import os
import sys

REPO_ROOT = Path("/kaggle/working/GraphGuard-AI").resolve()
DATA_ROOT = Path("/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe")
OUTPUT_DIR = Path(
    "/kaggle/working/graphguard_amlsim_v2_self_vs_graphsage_"
    "epoch_budget_sensitivity_seed2027"
)
SENSITIVITY_FILE = REPO_ROOT / "src/graph/run_amlsim_epoch_budget_sensitivity.py"
COMPARISON_FILE = REPO_ROOT / "src/graph/compare_amlsim_self_only_vs_graphsage.py"
PREFLIGHT_FILE = REPO_ROOT / "src/graph/kaggle_graphsage_preflight.py"

assert REPO_ROOT.is_dir(), f"Repository directory does not exist: {REPO_ROOT}"
assert SENSITIVITY_FILE.is_file(), (
    f"Sensitivity runner is missing: {SENSITIVITY_FILE}. "
    "Transfer the reviewed local source file into this Kaggle checkout first."
)
assert COMPARISON_FILE.is_file(), f"Comparison runner is missing: {COMPARISON_FILE}"
assert PREFLIGHT_FILE.is_file(), f"Preflight script is missing: {PREFLIGHT_FILE}"
assert DATA_ROOT.is_dir(), f"Safe AMLSim bundle is not mounted: {DATA_ROOT}"

os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

print("sys.executable:", sys.executable)
print("os.getcwd():", os.getcwd())
print("repository root:", REPO_ROOT)
print("sensitivity runner:", SENSITIVITY_FILE)
assert Path.cwd().resolve() == REPO_ROOT
```

### Cell 2 — fresh-process Torch, PyG, and project import check

This runs in the notebook kernel's exact Python interpreter with an explicit repository working directory. It does not construct a model or start training.

```python
import os
import subprocess
import sys

import_probe = r'''
import importlib
import os
import sys

print("sys.executable:", sys.executable)
print("os.getcwd():", os.getcwd())
print("sys.path[0]:", sys.path[0])

import torch
print("torch version:", torch.__version__)
print("torch file:", torch.__file__)
torch_utils = importlib.import_module("torch._utils")
assert torch._utils is torch_utils
print("torch._utils file:", torch_utils.__file__)

import torch_geometric
from torch_geometric.nn import SAGEConv
print("PyG version:", torch_geometric.__version__)
print("SAGEConv:", SAGEConv.__module__)

import src.graph.compare_amlsim_self_only_vs_graphsage as comparison
import src.graph.run_amlsim_epoch_budget_sensitivity as sensitivity
print("comparison module:", comparison.__file__)
print("sensitivity module:", sensitivity.__file__)
'''

KAGGLE_ENV = {
    **os.environ,
    "CUDA_VISIBLE_DEVICES": "0",
    "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
}
subprocess.run(
    [sys.executable, "-c", import_probe],
    cwd=REPO_ROOT,
    env=KAGGLE_ENV,
    check=True,
)
```

If this cell fails at `torch._utils`, save the printed Python and Torch paths and the traceback. If it passes in this fresh process but the notebook import in Cell 3 fails, restart the notebook kernel and rerun from Cell 1.

### Cell 3 — notebook import and safe-bundle preflight

```python
import importlib
import subprocess
import sys
from pathlib import Path

sensitivity = importlib.import_module(
    "src.graph.run_amlsim_epoch_budget_sensitivity"
)
assert Path(sensitivity.__file__).resolve() == SENSITIVITY_FILE
print("notebook import:", sensitivity.__file__)

subprocess.run(
    [
        sys.executable,
        "-m",
        "src.graph.kaggle_graphsage_preflight",
        "--data-root",
        str(DATA_ROOT),
    ],
    cwd=REPO_ROOT,
    env=KAGGLE_ENV,
    check=True,
)
```

Proceed only if the preflight passes. It checks the safe bundle, approved feature schema, split/label membership, graph integrity, and CUDA `SAGEConv` execution. The runner consumes only the safe bundle's train/validation split and labels; test membership and test labels are not present in the bundle.

### Cell 4 — run the separate 60-epoch sensitivity experiment

```python
assert not OUTPUT_DIR.exists(), f"Refusing to overwrite existing output: {OUTPUT_DIR}"

subprocess.run(
    [
        sys.executable,
        "-m",
        "src.graph.run_amlsim_epoch_budget_sensitivity",
        "--data-root",
        str(DATA_ROOT),
        "--output-dir",
        str(OUTPUT_DIR),
        "--device",
        "cuda",
    ],
    cwd=REPO_ROOT,
    env=KAGGLE_ENV,
    check=True,
)
```

The CLI fixes seed 2027, maximum 60 epochs, and patience 10 for both models. It does not accept overrides for those settings. The output path is separate from the original comparison and smoke-test outputs, and the runner refuses an existing output directory.
## Expected outputs

The separate output root contains:

- `comparison.json` and `comparison.csv` with the two selected validation results and shared settings;
- `epoch_budget_sensitivity_summary.json` with each model's best AP epoch(s), best ROC-AUC epoch(s), selected checkpoint epoch, selected threshold, logged epoch count and split identity;
- `self_only_mlp/` and `graphsage/`, each containing `run_config.json`, every-epoch `training_log.jsonl`, `best_checkpoint.pt`, `latest_checkpoint.pt`, `feature_normalization.json`, `validation_metrics.json`, `validation_predictions.csv`, and `reproducibility_metadata.json`.

The prediction files remain validation-only. Checkpoints are model outputs and must not be committed. Preserve this output separately from the recovered 30-epoch comparison and from the three-epoch smoke test.

## Resource estimate

This is a 20,000-node, 120,558-transaction full-batch graph with small models. Plan for a single Kaggle CUDA GPU, CUDA-enabled PyTorch and compatible PyTorch Geometric as verified by preflight. Estimated model working memory is roughly 1–2 GB, with at least 4 GB of free GPU memory recommended to leave room for framework/runtime overhead. This is an estimate, not a measured peak for the 60-epoch run.

The prior 30-budget run used 30 MLP epochs and 27 GraphSAGE epochs. A 60-budget rerun may use up to 60 MLP epochs while GraphSAGE may early-stop sooner. Budget roughly 5–10 minutes on a Kaggle T4-class runtime, depending on per-epoch timing and session conditions. The comparison is sequential and writes small checkpoints/logs; retain the full output directory before the Kaggle session ends.

## CPU fixture tests

Run the focused synthetic-fixture tests locally without touching the real AMLSim bundle or using a GPU:

```powershell
python -m unittest discover -s tests -p "test_amlsim_epoch_budget_sensitivity.py" -v
```

They verify the 60-epoch setting, separate experiment identity, matching split/feature contract, separate AP and ROC-AUC epoch reporting, selected checkpoint/threshold reporting, validation-only prediction IDs, and absence of test membership or labels from the fixture inputs.
