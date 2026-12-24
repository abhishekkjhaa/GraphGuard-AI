# AMLSim v2 90-epoch MLP multi-seed robustness protocol

## Purpose and fixed design

This experiment repeats the existing 90-epoch self-only MLP run with model seeds 42, 123, and 2026. Seed 2027 remains the read-only reference and is not rerun. The experiment changes only the model initialization/training seed.

For every run, the split seed remains 2027 with assignment SHA-256 `4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2`. The runner also checks the reference feature-file SHA-256, train/validation label digest, and exact 19-feature order before training. The prediction unit, safe bundle, model architecture, normalization method, optimizer, learning rate, weight decay, dropout, balanced BCE loss, patience, checkpoint rule, and validation F1 threshold selection remain unchanged.

The split manifest loader reads train and validation membership only. Test membership is not requested. Train/validation label loading uses the safe bundle and parses only the train/validation targets; no test label or test-derived metric is used.

## Output isolation

The orchestrator refuses an existing output root before starting and gives each additional seed an independent directory:

- `convergence_90_seed42/`
- `convergence_90_seed123/`
- `convergence_90_seed2026/`

The existing seed-2027 output is outside this root and remains read-only. Each seed directory contains the same artifacts as the single-seed runner: experiment config, convergence summary, MLP run config, every-epoch log, best/latest checkpoints, normalization, validation metrics/predictions, and reproducibility metadata. The multi-seed root receives `multiseed_summary.json` and `multiseed_summary.csv`.

## Aggregation

For each seed, report selected checkpoint epoch, selected validation threshold, PR-AUC, ROC-AUC, F1, and target attainment. These are all from the checkpoint selected by the existing lexicographic validation PR-AUC then ROC-AUC rule; F1 uses the existing per-run validation-selected threshold.

Report mean, sample standard deviation (`ddof=1`), minimum, and maximum for PR-AUC, ROC-AUC, and F1 for:

1. New seeds 42, 123, and 2026 (`n=3`).
2. Seeds 42, 123, 2026, and the seed-2027 reference (`n=4`).

The seed-2027 reference row uses the already saved 90-epoch metrics and threshold (PR-AUC 0.7261418027091231, ROC-AUC 0.9004437157022378, F1 0.7228525121555915, selected epoch 90, threshold 0.7103161215782166); do not recompute it, retrain it, or write into its directory. These values are kept as frozen reference metadata in the orchestrator. The single-seed runner's separate 60-epoch reference constants remain in use only for its predeclared ROC deterioration target. Statistics are descriptive summaries of validation variability, not confidence intervals or significance tests.

The aggregator accepts exactly one result for each of seeds 42, 123, 2026, and 2027. It rejects duplicates, missing or unexpected seeds, and non-finite selected-checkpoint metrics. It writes aggregate JSON/CSV only after all three new runs complete successfully. If any run fails, the process exits without an aggregate; the partial output root is intentionally left in place and must be preserved for diagnosis or moved aside before a fresh execution. It is never silently reused.

## Kaggle execution

Use the committed repository checkout and the existing safe Kaggle dataset. Keep Kaggle's CUDA-enabled PyTorch; do not install or upgrade it. The runner's preflight repeats reference hashes before each seed run.

Notebook setup should set `REPO_ROOT`, `DATA_ROOT`, and the new output root explicitly, change the working directory to the repository, confirm CUDA/PyTorch/PyG compatibility, run the existing safe-bundle preflight, and confirm that the new output root does not exist. Preserve Kaggle's existing CUDA-enabled `torch==2.11.0+cu130`; use the existing `torch_geometric==2.8.0` if already installed. Do not install, upgrade, or replace PyTorch. If PyG is absent, install only a compatible PyG package without changing PyTorch, then repeat the fresh-process import and CUDA compatibility checks before preflight. The orchestrator command is:

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m src.graph.run_amlsim_mlp_multiseed_robustness --data-root /kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe --output-root /kaggle/working/graphguard_amlsim_v2_mlp_multiseed_robustness_seed2027 --device cuda
~~~

This command runs only seeds 42, 123, and 2026. Do not run the command until the setup and preflight pass. The orchestrator runs sequentially on one GPU.

## CPU fixture tests

From the project root:

~~~powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_amlsim_mlp_convergence_90.py" -v
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_amlsim_mlp_multiseed_robustness.py" -v
~~~

The fixtures use synthetic train/validation rows, check seed passthrough while split identity stays fixed, verify output isolation and overwrite refusal, enforce exact aggregation membership and sample statistics, validate reference metrics/targets, and confirm a failed run cannot write a partial aggregate. They do not read real or test data.

## Resource estimate and limitations

The 90-epoch protocol estimates 2–8 minutes for one MLP run on a Kaggle T4. Three sequential repetitions should take roughly 6–24 minutes, plus session startup and preflight. Based on the existing result archive, outputs should use well under 1 MB per run (roughly a few hundred KB including checkpoints/logs); plan under 1 MB total for the three runs, excluding Kaggle/runtime overhead. These are estimates, not measured timings.

All seeds use the same validation accounts and labels. The observed spread reflects training randomness under one fixed split; it does not measure split variability or independent generalization. Thresholds are selected separately on the same validation set, so per-seed F1 and target attainment are descriptive. The synthetic provisional AMLSim labels, one fixed split, and absence of untouched test evaluation limit conclusions. Do not claim statistical significance, production suitability, or real-world AML performance.
