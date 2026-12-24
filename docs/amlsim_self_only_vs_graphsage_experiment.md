# AMLSim v2 self-only MLP vs GraphSAGE comparison

**Status:** implementation and CPU tests only. No GPU comparison has been launched.
**Purpose:** measure whether directional graph message passing adds validation signal over the same approved account features.

## Controlled design

Both arms read the same safe Kaggle bundle and v2 train/validation manifest. They use the same 19 approved features, seed 2027, train-only feature means and standard deviations, Adam optimizer, learning rate `0.001`, weight decay `0.0001`, dropout `0.1`, balanced `BCEWithLogitsLoss`, maximum 30 epochs, patience 10, validation average precision checkpoint selection, and validation F1 threshold selection.

The self-only arm is a two-hidden-layer MLP (`19 -> 48 -> 48 -> 1`) with ReLU and dropout after each hidden layer. It receives one row per account and has no edge input. It has 3,361 trainable parameters. The existing directional GraphSAGE keeps hidden width 16 and has 3,377 trainable parameters, a difference of 16 parameters (0.47%). GraphSAGE keeps its inbound/outbound message passing unchanged.

The models are trained in separate output directories with the same initial seed. The graph run uses the existing GraphSAGE trainer. A comparison JSON and CSV report validation metrics and parameter counts side by side. The predefined practical screen is an absolute GraphSAGE validation PR-AUC gain of at least 0.02 with no more than a 0.02 absolute ROC-AUC drop. This is an exploratory decision rule, not a statistical significance test.

## Label and split boundary

The comparison process reads only the safe bundle’s train/validation manifest entries and the train/validation label file. It never reads test partition membership or test target values, and produces no test predictions or metrics. In keeping with the existing transductive benchmark, the feature table and transaction graph contain unlabeled node identifiers for graph alignment, including nodes that may belong to the holdout; those identifiers are not used to obtain or reconstruct test membership. The MLP does not load transaction edges. Neither model uses `fraudStep` or experimental repetition features.

The test holdout remains unused. Validation is used for checkpoint and threshold selection, so reported values are exploratory validation results. The AMLSim target remains provisional and synthetic; this experiment does not establish real-world AML capability.

## Kaggle execution after review and publication

Use the existing Kaggle GPU notebook and its safe dataset. After these source changes have been approved and are available on `origin/main`, run:

```python
%cd /kaggle/working/GraphGuard-AI
!git pull origin main

DATA_ROOT = "/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe"
OUTPUT_DIR = "/kaggle/working/graphguard_amlsim_v2_self_vs_graphsage_seed2027"

!CUDA_VISIBLE_DEVICES=0 python -m src.graph.compare_amlsim_self_only_vs_graphsage \
  --data-root "{DATA_ROOT}" \
  --output-dir "{OUTPUT_DIR}" \
  --device cuda \
  --seed 2027 \
  --epochs 30 \
  --patience 10
```

The runner refuses to overwrite an existing output directory. For a repeat, choose a new `OUTPUT_DIR`. This command trains both arms sequentially on CUDA device 0. It does not execute the benchmark test set.

## Outputs

The run root contains `comparison.json` and `comparison.csv`. Each model subdirectory (`self_only_mlp/` and `graphsage/`) contains its own `run_config.json`, `training_log.jsonl`, `latest_checkpoint.pt`, `best_checkpoint.pt`, `feature_normalization.json`, `validation_metrics.json`, `validation_predictions.csv`, and reproducibility metadata.

The validation prediction files contain validation account IDs, validation labels, scores and thresholded decisions only. No holdout labels are stored.

## Runtime and storage estimate

The three-epoch GraphSAGE smoke run took about 14 seconds on the observed Kaggle Tesla T4. A linear estimate puts 30 GraphSAGE epochs near 2.5 minutes; the MLP is expected to be faster. Allow about 3–5 minutes total for both arms, data loading and checkpoint writes. Epoch time varies with Kaggle runtime conditions.

For this small full-batch graph, the combined checkpoints, logs, predictions and metadata should require less than 1 MB. The safe input bundle is mounted read-only and is not copied into the experiment output.

## CPU tests

Run the focused suite without GPU training:

```powershell
python -m unittest discover -s tests -p "test_amlsim_self_only_comparison.py" -v
```
