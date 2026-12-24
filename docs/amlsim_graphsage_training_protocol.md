# AMLSim benchmark v2 directed GraphSAGE protocol

**Status:** implementation and synthetic CPU smoke tests only; the full AMLSim training experiment has not been run.
**Benchmark:** v2 stratified 60/20/20 node split, seed 2027.
**Prediction unit:** one account node.
**Target:** provisional `isFraud` only.

## Scope and estimand

This is a full-batch, static, terminal-graph, **transductive** account-classification experiment. The entire prepared transaction graph and all 19 primary feature rows, including unlabeled validation/test-node features, are visible as graph context. Training labels are used only in the training loss. Validation labels are used only for per-epoch model selection, early stopping, threshold selection, and validation metrics. The primary test labels are not parsed or used, and no test predictions or metrics are produced.

This estimates interpolation within this single synthetic AMLSim graph under provisional labels. It does not estimate future-period detection, unseen-graph performance, cross-dataset generalization, or real-world AML performance. The community-held-out stress test is not used here; its transaction boundary edges are not masked.

## Inputs and feature policy

- `benchmark_v2/primary_account_features_v2.csv`: exactly the schema's 19 approved columns.
- `benchmark_v2/feature_schema_v2.json`: the authoritative primary feature list and exclusions.
- `benchmark_v2/stratified_split_manifest_v2.json`: train/validation IDs only are accessed by the training loader. It never indexes test IDs or aggregate test-label counts.
- `20K_fanin200cycle200/transactions.csv`: prepared transaction rows and directed endpoints.
- `20K_fanin200cycle200/node_labels.csv`: provisional account target. Only train/validation target cells are split and converted to integers.

`fraudStep`, target-derived features, and all four experimental repetition features are forbidden. The primary feature builder's existing output is used directly; this pipeline does not recompute or modify benchmark artifacts. The raw account features are standardized with means and standard deviations fitted from training nodes only, then the same transform is applied to every node used in the transductive graph.

The label reader must scan the CSV by ID, but for any ID outside train and validation it skips the target tail without splitting, converting, retaining, counting, hashing, or validating it. This is an application-level code boundary, not OS-level isolation from the source file bytes. Validation labels are stored only for validation metric calculation. No all-node target tensor is created.

## Directed graph and duplicate handling

The transaction edge convention is `sourceNodeId -> targetNodeId` (sender to receiver). The loader reads every row of the prepared transaction table into an edge-index column; it never calls `to_undirected`, deduplicates, coalesces, or replaces the multigraph with a simple graph. Therefore every repeated account-pair transaction remains a repeated message edge. No transaction ID is invented.

For each SAGE layer:

- **Inbound channel:** pass the original edge index, so each receiver aggregates messages from transaction senders.
- **Outbound channel:** pass the row-reversed edge index, so each sender aggregates messages from transaction receivers.
- Each channel uses mean aggregation with its own root transform. The two outputs are concatenated and projected back to the hidden width.

Repeated edges contribute repeated messages to the mean. This preserves transaction multiplicity as relative neighbor weight; it does not make transaction amount/time a learned edge attribute in this baseline. Amount and simulation step are validated but not model inputs. The experiment does not assume simulation steps are calendar time.

All feature-table accounts are included as nodes, even if they have no incident transaction. PyG's `SAGEConv` root transform keeps isolated-node representations defined; an isolated node has no inbound/outbound neighbor messages but still receives its own transformed features.

## Architecture and optimization

`DirectedGraphSAGE` has two directional GraphSAGE layers. At each layer, incoming and outgoing `SAGEConv` representations are separately calculated, concatenated, and linearly combined. ReLU and dropout follow each combined layer. A final linear layer emits one **logit** per node. Training uses `BCEWithLogitsLoss`.

Hidden width, dropout, learning rate, weight decay, epochs, patience, seed, and device are command-line configurable. Defaults are hidden width 64, dropout 0.3, learning rate 0.001, weight decay 0.0001, maximum 200 epochs, patience 20, and seed 2027. The graph is small enough for full-batch execution on CPU or one CUDA GPU; this code does not require multi-GPU execution.

## Split use, class imbalance, and selection

Only the training-node logits are indexed into the loss, and the loss target tensor contains only training labels. Validation nodes are evaluated with `eval()` and `no_grad()` and never contribute to gradient loss. Each epoch is ranked by validation average precision (PR-AUC); ROC-AUC breaks exact AP ties. Patience stops training after consecutive non-improving epochs. The best epoch is selected from validation. A separate threshold is selected on that epoch's validation predictions to maximize validation F1; ties prefer higher precision and then higher threshold.

Class imbalance is handled through paired run configurations:

- `--class-weight none`: unweighted binary cross entropy.
- `--class-weight balanced`: `pos_weight = train_negative_count / train_positive_count`, calculated from training labels only.

Run both configurations with identical split, seed, architecture, and optimization settings, then report their validation results side by side. Do not resample validation data. This implementation makes no claim that weighting improves results; the full experiment has not been run. Any future architecture or hyperparameter search must use validation only and be recorded. Test labels cannot take part in selection.

## Determinism, checkpoints, and outputs

The pipeline seeds Python, NumPy, and PyTorch and disables cuDNN benchmarking. Full-batch CPU operations are expected to be reproducible for identical versions and inputs. CUDA scatter/reduction kernels can use atomics and may not be bitwise deterministic even with fixed seeds; record device/runtime details and interpret small run-to-run changes accordingly.

Every epoch appends a flushed JSONL training record and atomically writes `latest_checkpoint.pt`. Improvements atomically update `best_checkpoint.pt`. The latest checkpoint stores model and optimizer state, epoch, early-stopping state, best validation scores, and RNG state. Resume a stopped run with `--resume` and the same arguments/output directory. The output directory is ignored by Git and existing runs are not overwritten by default.

Successful output contains run configuration, train-fitted feature normalization values, best/latest checkpoints, training log, validation metrics and predictions, and package/device/input/split hashes. It contains no test labels or test metrics. Outputs default to `models/amlsim_benchmark_v2_graphsage_seed2027/`.

## Dependencies and Kaggle GPU runtime

The exact declared GraphSAGE test stack is `torch==2.10.0` and `torch-geometric==2.8.0`, in `requirements-gnn.txt`. PyG's basic `SAGEConv` works with the PyTorch dependency and does not need `pyg-lib`, `torch-scatter`, or `torch-sparse`; the PyG installation guide describes those as optional extras. The PyG 2.8 installation guide lists PyTorch 2.10 and Python 3.10–3.14 as supported combinations. See [PyG installation](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html).

For Kaggle, select a GPU accelerator in Notebook settings and verify the live image before the run:

```python
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU")
```

Requirements are one visible NVIDIA CUDA device and a CUDA-enabled PyTorch build compatible with PyG 2.8.0. The implementation uses one GPU even if the runtime exposes more than one. Keep Kaggle's preinstalled CUDA PyTorch build; install `torch-geometric==2.8.0` only after verifying the live PyTorch/CUDA pair. Do not replace it blindly with a CPU build. Core GraphSAGE does not need compiled PyG extension wheels. Kaggle says notebook images and preinstalled package versions change over time and GPU allocation can be queued or unavailable; capture actual versions, device name, and availability in run metadata rather than assuming a GPU model or quota. See [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) and [Kaggle efficient GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage).

For a local CPU environment matching the declared test pair:

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.10.0
python -m pip install torch-geometric==2.8.0
python -m unittest discover -s tests -p "test_amlsim_graphsage.py" -v
```

Install the repository's `requirements.txt` in the same environment for NumPy, scikit-learn, and the existing CPU pipeline dependencies. `requirements-gnn.txt` records the exact tested PyTorch/PyG pair; the explicit CPU wheel command avoids replacing it with a CUDA-enabled local wheel.

## Commands

Run the focused CPU tests:

```powershell
python -m unittest discover -s tests -p "test_amlsim_graphsage.py" -v
```

The full training command is documented for a later approved experiment, but was **not run** for this implementation task:

```powershell
python -m src.graph.train_amlsim_graphsage --device auto --class-weight balanced
```

Use `--device cpu` for CPU training, or compare balanced/unweighted runs with separate output directories (for example by passing `--class-weight none --output-dir models/amlsim_benchmark_v2_graphsage_unweighted_seed2027`). Use `--resume` only with the same run configuration and existing checkpoint directory.
