# AMLSim v2 GraphSAGE learning-rate sensitivity (90 epochs)

## Objective

Measure the effect of changing only the GraphSAGE learning rate from `0.001` to `0.0005` on the fixed AMLSim v2 validation split. This is a four-seed, paired sensitivity experiment. It is not a new model selection exercise and does not establish real-world AML capability.

## Fixed design

| Setting | Reference | Sensitivity |
| --- | --- | --- |
| Model seeds | 42, 123, 2026, 2027 | 42, 123, 2026, 2027 |
| Split seed | 2027 | 2027 |
| Features | Existing 19 approved AMLSim v2 features | Same, same order |
| Architecture | Two-layer directional mean GraphSAGE | Unchanged |
| Hidden channels | 16 | 16 |
| Dropout | 0.1 | 0.1 |
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | **0.0005** |
| Weight decay | 0.0001 | 0.0001 |
| Loss | Balanced BCE-with-logits, positive weight from train labels | Same |
| Normalization | Fit on training nodes only | Same |
| Epoch limit / patience | 90 / 10 | 90 / 10 |
| Checkpoint / threshold selection | Maximize validation PR-AUC, then ROC-AUC; select threshold by validation F1 | Same |

The runner reuses `train_amlsim_graphsage.run_training`; it does not edit the trainer or model. Before any training, it verifies the safe-bundle split, feature, and train/validation label hashes through the existing paired-comparison preflight. It then validates all four `0.001` reference runs, requiring the expected seeds and fixed configuration, split/schema hashes, reproducibility metadata, train-only normalization metadata, and test-boundary flags. After each run it verifies the normalization artifact matches the paired reference exactly. The supplied rounded PR-AUC references and selected epochs are checked as an additional identity check: 42 (0.7410, epoch 90), 123 (0.7629, epoch 90), 2026 (0.7800, epoch 90), and 2027 (0.4431, epoch 17). The tolerance for the displayed four-decimal AP values is `0.000051`.

The only changed model setting is learning rate. Seed, graph construction, architecture, label weighting, optimizer, regularization, data, normalization, budget, stopping, and validation selection stay fixed. The comparison uses paired per-seed deltas (`0.0005` minus `0.001`) and reports the mean AP and ROC-AUC deltas. No significance test is claimed.

## Data boundary and integrity

Use the safe Kaggle bundle at `/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe`. Preflight uses the fixed split assignment digest, approved feature file digest and train/validation label digest. The trainer reads only train and validation label values; its label loader skips all other rows without parsing their target cells. No test IDs, test labels, test membership, or test metrics are passed to or opened by this experiment. `fraudStep` and the four experimental features remain excluded. The transaction graph and features are the same transductive context used by the reference.

Reference data must be the original output from the 90-epoch paired comparison, including `paired_comparison.json` and all four `graphsage_seed{seed}` directories. Provide that directory in Kaggle at the default reference path below or pass a different `--reference-dir`. The implementation validates the four reference run configs, validation metrics, and reproducibility metadata before creating the sensitivity output. The reference directory is read-only to this runner.

## Outputs

The new output root is refused if it already exists and must not be inside the safe bundle or reference directory. Each seed directory is written by the existing trainer and contains:

- `best_checkpoint.pt` and `latest_checkpoint.pt`
- `training_log.jsonl`
- `validation_predictions.csv` and `validation_metrics.json`
- `feature_normalization.json`
- `run_config.json` and `reproducibility_metadata.json`

The root also contains `experiment_config.json`, `learning_rate_sensitivity_summary.json`, and `learning_rate_sensitivity_summary.csv`. Each summary row records the two selected epochs, validation PR-AUC and ROC-AUC values, and paired deltas. A mean delta row is included in the CSV. If a run fails, an aggregate is not written; the partial output directory is retained and protected from overwrite for review.

## Kaggle setup and execution

Use Kaggle's existing Python 3.13, PyTorch 2.11.0+cu130, and PyG 2.8.0 environment. Do not upgrade or reinstall PyTorch. Confirm the repository root, dataset bundle, and existing reference output are present first. No additional dependencies are needed.

From the repository root, after placing the original paired output at the reference path:

```bash
cd /kaggle/working/GraphGuard-AI
python -c "import torch, torch_geometric; print(torch.__version__, torch_geometric.__version__, torch.cuda.is_available())"
test -f src/graph/run_amlsim_graphsage_lr_sensitivity_90.py
test -f /kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe/split_manifest_kaggle.json
test -f /kaggle/working/graphguard_amlsim_mlp_graphsage_90_comparison/paired_comparison.json
test ! -e /kaggle/working/graphguard_amlsim_v2_graphsage_lr0005_sensitivity_90
CUDA_VISIBLE_DEVICES=0 python -m src.graph.run_amlsim_graphsage_lr_sensitivity_90 \
  --data-root /kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe \
  --reference-dir /kaggle/working/graphguard_amlsim_mlp_graphsage_90_comparison \
  --output-dir /kaggle/working/graphguard_amlsim_v2_graphsage_lr0005_sensitivity_90 \
  --device cuda
```

If the Kaggle session containing the baseline ended, transfer its original paired output directory into the specified path before running. Do not regenerate or edit the baseline to make validation pass. The runner rejects missing or mismatched reference artifacts before training.

## Resource estimate

On a Tesla T4, the previous four-seed 90-epoch GraphSAGE comparison was estimated at roughly 25–40 minutes including startup and artifact writes. This four-seed sensitivity run has the same workload and should be budgeted for approximately 25–40 minutes; early stopping can reduce it. The model fits comfortably within a T4's memory; budget 2–4 GB. Four checkpoints plus logs, predictions, and metadata should use less than roughly 20 MB. These are planning estimates, not measured outcomes. A lower learning rate does not guarantee fewer epochs or better results.

## Interpretation and limits

The same validation accounts and provisional synthetic AMLSim `isFraud` targets are used for every seed and rate. Report per-seed variation and the mean paired difference; do not describe repeated seeds as independent datasets. Seed 2027's earlier stopping despite later ROC-AUC progress is one motivation for examining stability, but this experiment keeps the existing PR-AUC-first checkpoint and early-stopping rule unchanged. Conclusions apply only to this split and protocol. They do not prove that the lower learning rate is better, statistically significant, or useful on real banking data.

## CPU tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_amlsim_graphsage_lr_sensitivity_90.py" -v
```
