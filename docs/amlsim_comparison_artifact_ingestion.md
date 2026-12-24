# AMLSim MLP vs GraphSAGE artifact ingestion

This utility accepts a downloaded ZIP from the comparison runner and copies a small allowlist of validation-only artifacts into a new project-owned directory. It validates archive names and content schemas before writing anything. It uses the Python standard library only; `.pt` checkpoints remain opaque bytes and are never loaded or executed.

## Expected Kaggle output layout

The actual runner creates a comparison root containing `comparison.json` and `comparison.csv`, with separate `self_only_mlp/` and `graphsage/` directories. Each model directory contains `run_config.json`, `training_log.jsonl`, `validation_metrics.json`, `validation_predictions.csv`, and `best_checkpoint.pt`. Kaggle may wrap this output in one or more parent folders inside the downloaded ZIP; the importer accepts such wrappers but requires one unique match for each expected relative path.

| Relative path | Purpose |
| --- | --- |
| `comparison.json`, `comparison.csv` | Shared settings, model names, and side-by-side validation results |
| `{model}/run_config.json` | Per-model architecture and seed |
| `{model}/training_log.jsonl` | Epoch loss and validation ranking metrics |
| `{model}/validation_metrics.json` | Selected epoch and validation metrics |
| `{model}/validation_predictions.csv` | Validation-only IDs, labels, scores, and thresholded predictions |
| `{model}/best_checkpoint.pt` | Best model weights, copied as opaque bytes |

Here `{model}` must be `self_only_mlp` or `graphsage`. These paths and column schemas match the files written in [the comparison runner](../src/graph/compare_amlsim_self_only_vs_graphsage.py) and [the GraphSAGE trainer](../src/graph/train_amlsim_graphsage.py). The run also creates `latest_checkpoint.pt`, normalization files, and reproducibility metadata, but this ingestion utility intentionally does not copy them. Other archive members, including unrelated outputs and any test-named files, are ignored and never extracted. Unsafe paths, duplicate ZIP members, links, encrypted files, or oversized archives are rejected.

## Validation and safety

Before extraction, the utility checks that all 12 required artifacts exist exactly once, the experiment and model names match, the experiment and both model seeds match the expected seed, the prediction and comparison CSV schemas match the runner, both validation prediction files have identical IDs and labels, and logs and metrics have valid basic structures. Validation predictions must contain only binary labels/decisions and scores in `[0, 1]`. It does not read any other labels or infer test membership.

It writes only under the project `reports/` or `models/` directories, refuses an existing destination, extracts to a temporary sibling directory, and then renames the completed result into place. `artifact_manifest.json` records the source ZIP hash and, for each extracted file, the archive member, stored filename, uncompressed byte size, and SHA-256 hash. Checkpoint hashes are computed from their bytes without deserialization.

## Command

From the project root, after downloading the Kaggle experiment ZIP:

```powershell
python -m src.graph.ingest_amlsim_comparison_artifacts `
  "C:\Users\VIVOBOOK\Downloads\graphguard_amlsim_v2_self_vs_graphsage_seed2027.zip" `
  --expected-seed 2027 `
  --output-dir "reports\amlsim_self_vs_graphsage_seed2027_ingested"
```

The destination must not already exist. Choose a new directory for a subsequent ingestion. If required artifacts are missing or incompatible, the command fails without creating the destination and names the missing or invalid artifact.

## Focused tests

```powershell
python -m unittest discover -s tests -p "test_amlsim_artifact_ingestion.py" -v
```
