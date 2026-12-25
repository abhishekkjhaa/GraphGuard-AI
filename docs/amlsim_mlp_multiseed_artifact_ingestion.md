# AMLSim 90-epoch MLP multi-seed artifact ingestion

## Scope

`src.graph.ingest_amlsim_mlp_multiseed_artifacts` imports selected run metadata from a user-downloaded Kaggle ZIP. It validates seeds 42, 123, 2026 and the frozen seed-2027 reference, validates each imported member's ZIP CRC and SHA-256, and independently recomputes the aggregate statistics. It does not load checkpoints, datasets, or prediction files. It scans member names and rejects unexpected files before opening archive contents, so test labels and test membership are never read or parsed.

The importer writes only to a new directory under `reports/` and refuses to overwrite an existing destination. It does not modify model code, training outputs, or the reference run. The resulting generated report directory is ignored by Git.

## Exact ZIP contents

One optional common wrapper directory is allowed. Relative to that wrapper, include exactly these 18 files:

```text
convergence_90_seed42/convergence_summary.json
convergence_90_seed42/experiment_config.json
convergence_90_seed42/self_only_mlp/run_config.json
convergence_90_seed42/self_only_mlp/validation_metrics.json
convergence_90_seed42/self_only_mlp/reproducibility_metadata.json
convergence_90_seed123/convergence_summary.json
convergence_90_seed123/experiment_config.json
convergence_90_seed123/self_only_mlp/run_config.json
convergence_90_seed123/self_only_mlp/validation_metrics.json
convergence_90_seed123/self_only_mlp/reproducibility_metadata.json
convergence_90_seed2026/convergence_summary.json
convergence_90_seed2026/experiment_config.json
convergence_90_seed2026/self_only_mlp/run_config.json
convergence_90_seed2026/self_only_mlp/validation_metrics.json
convergence_90_seed2026/self_only_mlp/reproducibility_metadata.json
aggregated_existing_runs/multiseed_summary.json
aggregated_existing_runs/multiseed_summary.csv
aggregated_existing_runs/reference_metadata.json
```

The CSV schema is `seed,selected_checkpoint_epoch,threshold,pr_auc_average_precision,roc_auc,f1`. The JSON schema must match the current multi-seed runner. Do not include checkpoints, predictions, logs, datasets, test artifacts, or other files; extras are rejected.

## Export from Kaggle

The following cell builds a fresh, minimal ZIP from the completed Kaggle output directory. It writes frozen metadata for the audited seed-2027 reference and does not inspect any test data.

```python
from pathlib import Path
import json
import zipfile

ROOT = Path("/kaggle/working/graphguard_amlsim_mlp_multiseed_robustness")
AGG = ROOT / "aggregated_existing_runs"
ZIP_PATH = Path("/kaggle/working/graphguard_amlsim_mlp_multiseed_robustness_safe_export.zip")
assert ROOT.is_dir() and AGG.is_dir()
assert not ZIP_PATH.exists(), f"Refusing to overwrite {ZIP_PATH}"

features = [
    "init_balance", "in_tx_count", "out_tx_count", "total_tx_count",
    "in_unique_counterparties", "out_unique_counterparties", "unique_counterparties",
    "in_value_sum", "out_value_sum", "in_value_mean", "out_value_mean", "net_inflow",
    "in_active_step_count", "out_active_step_count", "active_step_count",
    "first_seen_step", "last_seen_step", "reciprocal_counterparties", "self_loop_count",
]
reference = {
    "experiment": "amlsim_v2_self_only_mlp_convergence_90",
    "seed": 2027, "split_seed": 2027,
    "split_assignments_sha256": "4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2",
    "feature_file_sha256": "d88bcd2afee7c46a925f5391f21b8dd97f6d29289a7af06110bf75c0b2e01efd",
    "train_validation_label_sha256": "5dc1b7772dcb899ed81cbc7812be506dab699956b8ea419465894ddecd7146c4",
    "feature_names": features,
    "selected_checkpoint_epoch": 90, "threshold": 0.7103161215782166,
    "selected_validation_metrics": {
        "pr_auc_average_precision": 0.7261418027091231,
        "roc_auc": 0.9004437157022378,
        "f1": 0.7228525121555915,
        "threshold": 0.7103161215782166,
    },
    "targets_met": {"validation_pr_auc": True, "roc_auc_deterioration": True, "validation_f1": True},
    "test_split_membership_accessed": False, "test_labels_parsed": False,
}
reference_path = AGG / "reference_metadata.json"
if reference_path.exists():
    raise FileExistsError(f"Refusing to overwrite {reference_path}")
reference_path.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n")

names = [
    "aggregated_existing_runs/multiseed_summary.json",
    "aggregated_existing_runs/multiseed_summary.csv",
    "aggregated_existing_runs/reference_metadata.json",
]
for seed in (42, 123, 2026):
    run = f"convergence_90_seed{seed}"
    names += [f"{run}/convergence_summary.json", f"{run}/experiment_config.json",
              f"{run}/self_only_mlp/run_config.json", f"{run}/self_only_mlp/validation_metrics.json",
              f"{run}/self_only_mlp/reproducibility_metadata.json"]
missing = [name for name in names if not (ROOT / name).is_file()]
assert not missing, f"Missing export files: {missing}"
with zipfile.ZipFile(ZIP_PATH, "x", compression=zipfile.ZIP_DEFLATED) as archive:
    for name in names:
        archive.write(ROOT / name, arcname=name)
with zipfile.ZipFile(ZIP_PATH, "r") as archive:
    assert archive.testzip() is None
    assert len(archive.namelist()) == 18
print("Created", ZIP_PATH, "with 18 allowlisted artifacts")
```

## Local ingestion

From the GraphGuard project root, use a new destination:

```powershell
.venv\Scripts\python.exe -m src.graph.ingest_amlsim_mlp_multiseed_artifacts `
  "C:\Users\VIVOBOOK\Downloads\graphguard_amlsim_mlp_multiseed_robustness_safe_export.zip" `
  --output-dir "reports\amlsim_mlp_multiseed_robustness_seed2027_ingested"
```

On success, the report directory contains the 18 imported metadata files, `artifact_manifest.json` with each imported file's byte size and SHA-256, and `post_ingestion_audit.md`. The source ZIP itself is not copied into the project.

## Checks performed

- Rejects missing, duplicate, ambiguous, unsafe, encrypted, oversized, corrupt, and unexpected archive members.
- Requires exact seeds 42, 123, 2026, and reference seed 2027; split seed must be 2027.
- Verifies fixed split, feature, and train/validation label digests and the exact 19-feature order.
- Cross-checks seed identity, training settings, selected checkpoint epochs, validation metrics, thresholds, and explicit false test-boundary flags.
- Checks aggregate JSON and CSV against the individual per-seed summaries and the frozen reference metrics.
- Recomputes mean, sample standard deviation (`ddof=1`), minimum, and maximum for both defined seed groups and rejects any mismatch.

## Interpretation and limitations

The audit reports descriptive validation results from the same fixed split of synthetic AMLSim data with provisional labels. Seed variability on the same accounts is not independent generalization, a confidence interval, a significance test, or evidence of production AML performance. No test metrics are computed.

## CPU test

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_amlsim_mlp_multiseed_artifact_ingestion.py" -v
```
