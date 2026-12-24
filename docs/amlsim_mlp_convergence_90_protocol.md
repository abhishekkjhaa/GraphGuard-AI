# AMLSim v2 self-only MLP 90-epoch convergence experiment

## Purpose

This is a separate MLP-only convergence experiment following the 60-epoch sensitivity run. It reuses the existing SelfOnlyMLP architecture and the existing CPU/GPU training implementation. The only training-budget change is a maximum of 90 epochs; patience remains 10. It does not train GraphSAGE and does not alter the original 30-epoch or 60-epoch outputs.

Experiment identity: amlsim_v2_self_only_mlp_convergence_90

Reference: amlsim_v2_mlp_vs_graphsage_epoch_budget_sensitivity_60, seed 2027, split SHA-256 4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2.

## Controlled settings and preflight

- Dataset: the existing safe Kaggle AMLSim v2 bundle.
- Split: the exact reference stratified split, seed 2027 and assignment hash above. The runner checks it before training.
- Features: the exact 19 approved primary features in the reference order. The runner checks both feature schema and the source feature-file SHA-256 against the reference.
- Labels: provisional AMLSim isFraud, read only for train and validation IDs. The runner checks the train/validation label digest against the reference. The split loader reads only train and validation membership; the label loader skips all other rows without parsing their target values.
- Architecture and optimization: existing SelfOnlyMLP, width 48, dropout 0.1, Adam, learning rate 0.001, weight decay 0.0001, balanced BCE-with-logits loss, and training-node-only normalization.
- Seed: 2027. Maximum epochs: 90. Patience: 10.
- Selection: the existing lexicographic validation PR-AUC then ROC-AUC checkpoint rule. The existing validation F1 threshold selection is unchanged.
- Test boundary: test IDs and test labels are not loaded or used. No test-derived metric is produced.

Before training, the runner verifies the safe bundle's split hash, feature hash/schema and train/validation label hash. A mismatch stops the run. It refuses to overwrite an existing output directory.

## Predeclared practical targets

Targets are evaluated on the selected validation checkpoint and do not alter training or selection:

- Validation PR-AUC at least 0.6441.
- ROC-AUC deterioration no greater than 0.01 absolute from the 60-epoch MLP reference of 0.8699027692457595. This means selected-checkpoint ROC-AUC at least 0.8599027692457595.
- Validation F1 at least 0.6071.

These are practical improvement targets, not statistical significance tests. Report each target separately as met or not met. Do not tune settings or thresholds to satisfy them.

## Local CPU fixture test

From the project root:

~~~powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_amlsim_mlp_convergence_90.py" -v
~~~

The fixture uses only train/validation membership and includes a malformed out-of-split label row to verify the existing loader skips its target value. It does not use real data or GPU execution.

## Kaggle setup and preflight

Do not install or replace Kaggle's CUDA-enabled PyTorch. Make sure the new runner and comparison implementation are present in the checkout. Set the repository root explicitly, then execute these notebook cells in order.

### Cell 1 — root, paths, and module checks

~~~python
from pathlib import Path
import os
import sys

REPO_ROOT = Path("/kaggle/working/GraphGuard-AI").resolve()
DATA_ROOT = Path("/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe")
OUTPUT_DIR = Path("/kaggle/working/graphguard_amlsim_v2_self_only_mlp_convergence_90_seed2027")
RUNNER = REPO_ROOT / "src/graph/run_amlsim_mlp_convergence_90.py"
COMPARISON = REPO_ROOT / "src/graph/compare_amlsim_self_only_vs_graphsage.py"

assert REPO_ROOT.is_dir(), f"Missing repository root: {REPO_ROOT}"
assert DATA_ROOT.is_dir(), f"Missing safe bundle: {DATA_ROOT}"
assert RUNNER.is_file(), f"Missing 90-epoch runner: {RUNNER}"
assert COMPARISON.is_file(), f"Missing existing comparison implementation: {COMPARISON}"
assert not OUTPUT_DIR.exists(), f"Refusing to overwrite: {OUTPUT_DIR}"
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
print("sys.executable:", sys.executable)
print("os.getcwd():", os.getcwd())
print("repository root:", REPO_ROOT)
~~~

### Cell 2 — fresh-process import and device check

~~~python
import os
import subprocess
import sys

probe = r'''
import importlib, os, sys, torch
print("python:", sys.executable)
print("cwd:", os.getcwd())
print("torch:", torch.__version__, torch.__file__)
assert torch.__version__ == "2.11.0+cu130", "Use Kaggle's existing PyTorch build; do not reinstall it"
torch_utils = importlib.import_module("torch._utils")
assert torch._utils is torch_utils
assert torch.cuda.is_available(), "CUDA is unavailable"
print("GPU 0:", torch.cuda.get_device_name(0))
import torch_geometric
assert torch_geometric.__version__ == "2.8.0", "Unexpected PyG version; do not change packages for this run"
print("PyG:", torch_geometric.__version__, torch_geometric.__file__)
from torch_geometric.nn import SAGEConv
print("SAGEConv import:", SAGEConv.__module__)
import src.graph.compare_amlsim_self_only_vs_graphsage
import src.graph.run_amlsim_mlp_convergence_90 as runner
print("runner:", runner.__file__)
'''
env = {
    **os.environ,
    "CUDA_VISIBLE_DEVICES": "0",
    "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
}
subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, env=env, check=True)
~~~

### Cell 3 — safe-bundle preflight

~~~python
import subprocess
import sys

subprocess.run(
    [
        sys.executable,
        "-m",
        "src.graph.kaggle_graphsage_preflight",
        "--data-root",
        str(DATA_ROOT),
    ],
    cwd=REPO_ROOT,
    env=env,
    check=True,
)
~~~

Proceed only if the import and preflight cells pass. Preflight checks bundle files/schema, split and label membership, feature count, graph integrity, and a CUDA SAGEConv operation. It does not train a model.

## Exact GPU execution command

This is the only cell that starts training. It uses GPU 0 and the notebook kernel's Python interpreter:

~~~python
assert not OUTPUT_DIR.exists(), f"Refusing to overwrite: {OUTPUT_DIR}"
subprocess.run(
    [
        sys.executable,
        "-m",
        "src.graph.run_amlsim_mlp_convergence_90",
        "--data-root",
        str(DATA_ROOT),
        "--output-dir",
        str(OUTPUT_DIR),
        "--device",
        "cuda",
    ],
    cwd=REPO_ROOT,
    env=env,
    check=True,
)
~~~

Equivalent shell command from the repository root:

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m src.graph.run_amlsim_mlp_convergence_90 --data-root /kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe --output-dir /kaggle/working/graphguard_amlsim_v2_self_only_mlp_convergence_90_seed2027 --device cuda
~~~

## Expected outputs

The separate output root contains:

- experiment_config.json with experiment identity, exact reference split/features/label hashes, fixed settings and practical targets;
- convergence_summary.json with epochs executed, best PR-AUC epoch(s), best ROC-AUC epoch(s), selected checkpoint epoch, selected validation metrics, target outcomes and test-boundary flags;
- self_only_mlp/run_config.json;
- self_only_mlp/training_log.jsonl with training loss, validation PR-AUC and validation ROC-AUC for every executed epoch;
- self_only_mlp/best_checkpoint.pt and latest_checkpoint.pt;
- self_only_mlp/feature_normalization.json, validation_metrics.json, validation_predictions.csv and reproducibility_metadata.json.

The runner stores no test predictions or labels. The checkpoints and predictions are generated artifacts; keep them outside Git.

## Resource estimate

This is one small full-batch MLP on 20,000 nodes and 19 float32 features. Feature storage is about 1.5 MB, with small hidden layers (width 48). The model workload should fit comfortably on a Kaggle T4; reserve roughly 1–2 GB GPU memory for framework/runtime overhead. Estimated runtime is approximately 2–8 minutes, depending on device and session load. These are planning estimates, not measured results. No GPU run has been started as part of preparing this protocol.

## Interpretation limits

The reference and sensitivity target use synthetic AMLSim provisional account labels and one fixed stratified validation split. The 90-epoch experiment is a convergence check, not an independent test evaluation. The reference MLP was still improving at epoch 60. Reaching a target or a later checkpoint does not establish real-world AML performance, production suitability or statistical significance. Preserve the 30- and 60-epoch experiment directories unchanged.
