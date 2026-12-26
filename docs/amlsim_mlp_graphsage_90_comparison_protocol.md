# AMLSim v2 90-epoch MLP vs GraphSAGE paired comparison

## Objective and fixed protocol

This experiment compares the already completed self-only MLP validation results with newly trained directional GraphSAGE runs. It does not retrain the MLP. Model seeds are 42, 123, 2026, and 2027; split seed remains 2027 for every pair. It uses the existing AMLSim v2 safe bundle, the unchanged 19 approved features, the existing GraphSAGE architecture, and the fixed train/validation split.

Both models use the same Adam optimizer (learning rate 0.001, weight decay 0.0001), dropout 0.1, balanced BCE-with-logits loss with positive weight calculated from training labels, training-node-only feature normalization, maximum 90 epochs, and patience 10. MLP width remains 48; GraphSAGE width remains 16, preserving the existing directional message-passing architecture. Each model's `seed` matches within a pair. The shared experiment configuration is otherwise unchanged.

The MLP source is the verified 18-artifact metadata report `amlsim_mlp_multiseed_robustness_seed2027_ingested_v3`. Before use, the runner checks hashes and sizes from its artifact manifest and confirms model seed, fixed split seed/hash, feature hash, train/validation label digest, feature order, selected epoch, and false test-boundary flags. MLP validation results are copied as metadata; no MLP model is retrained or loaded. The runner uses only MLP selected validation metrics and never reads test data.

## Checkpoint and threshold selection

GraphSAGE reuses the existing trainer's selection policy: lexicographically maximize validation PR-AUC, then validation ROC-AUC, with early stopping after 10 consecutive non-improving epochs. The selected checkpoint's threshold maximizes validation F1 with the existing tie-break rules. Existing MLP results were selected using the same protocol and each MLP threshold was selected on validation data. No test labels or test membership are loaded.

## Metrics and decision criteria

Report per seed, for each model: selected epoch, validation PR-AUC/average precision, ROC-AUC, F1, and threshold. Report paired deltas as GraphSAGE minus MLP. The primary metric is PR-AUC; ROC-AUC guards against a broad ranking decline. No confidence interval or significance test is claimed.

Predeclared practical screen: GraphSAGE is considered to add useful validation signal only when the four-seed mean paired PR-AUC gain is at least 0.02, the mean ROC-AUC delta is at least -0.02, and PR-AUC delta is positive for at least three of four seeds. Report each seed and the mean even if the screen is not met. This screen is a decision aid, not proof of generalization.

## Test boundary and graph context

The runner passes only the safe bundle's train/validation manifest, approved features, transaction graph, and `train_validation_labels.csv` to the existing GraphSAGE trainer. That loader reads train and validation membership only and skips other label rows without parsing their target values. The feature table and transaction graph are transductive unlabeled context, consistent with the existing protocol. `fraudStep`, test labels, and test split membership are not inputs. The split, feature, and train/validation label hashes must match the fixed benchmark values before MLP results are accepted; GraphSAGE's existing data loading is unchanged.

## Inputs, outputs, and Kaggle execution

Input MLP metadata directory: `/kaggle/working/GraphGuard-AI/reports/amlsim_mlp_multiseed_robustness_seed2027_ingested_v3`. Upload/copy the verified report directory into that repository path in Kaggle. The safe bundle remains mounted at `/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe`.

Output directory is new and non-overwriting: `/kaggle/working/graphguard_amlsim_v2_mlp_vs_graphsage_90_seed_paired/`. Outputs are four GraphSAGE run directories with configs, train-only normalization, logs, checkpoints, validation metrics/predictions, and reproducibility metadata, plus `paired_comparison.json` and `paired_comparison.csv`. Keep generated outputs out of Git.

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.graph.run_amlsim_mlp_graphsage_90_comparison \
  --data-root /kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe \
  --mlp-artifacts-dir /kaggle/working/GraphGuard-AI/reports/amlsim_mlp_multiseed_robustness_seed2027_ingested_v3 \
  --output-dir /kaggle/working/graphguard_amlsim_v2_mlp_vs_graphsage_90_seed_paired \
  --device cuda
```

Use Kaggle's existing CUDA-enabled PyTorch; do not upgrade or replace it. Confirm PyTorch/PyG import and CUDA availability before running. The output path must not exist.

## Resource estimate

The prior 3-epoch GraphSAGE smoke run was approximately 14 seconds on a Tesla T4. A linear estimate is around 7 minutes per 90-epoch run; four sequential runs may take roughly 25–40 minutes including loading and checkpoint writes. Plan for 2–4 GB GPU memory and under 20 MB output storage for four checkpoints, logs, and predictions. These are planning estimates, not measured outcomes; early stopping may reduce runtime.

## Limits

All four pairs share one synthetic stratified validation split and provisional AMLSim account labels. Results reflect validation behavior and seed sensitivity on these accounts, not independent generalization or real-world AML capability. MLP and GraphSAGE have different architectures and parameterization by design; equal training settings and parameter counts are not claimed. No GPU training has been performed as part of implementing this runner.

## CPU fixture tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_amlsim_mlp_graphsage_90_comparison.py" -v
```
