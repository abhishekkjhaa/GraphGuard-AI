# GraphGuard AI

GraphGuard AI is an AML research workbench for two separate synthetic datasets: SynthAML and IBM AMLSim. It is not connected to customer banking systems and does not establish real-world AML detection performance.

## Current implementation

- **SynthAML:** `data/full_merged.parquet` is preserved locally. Dataset-specific analysis, modelling, backend, and frontend pipelines have not yet been implemented.
- **IBM AMLSim:** the official IBM-Labs source checkout and three 20K sample archives are preserved under `data/raw/amlsim/`. The selected `20K_fanin200cycle200` sample has a project-owned prepared copy under `data/processed/amlsim/`.
- **AMLSim benchmark v1:** retained as an earlier benchmark and audit artifact.
- **AMLSim benchmark v2:** a deterministic stratified 60/20/20 static transductive account-node benchmark, with 19 primary features and four repetition-related experimental features stored separately. The primary split uses seed 2027.
- **CPU baselines:** Logistic Regression and Random Forest have been trained using training labels only, with model and threshold selection on validation data. The code scans label rows to identify account IDs but does not parse or use test target values; no test metrics are reported. See the [validation report](reports/amlsim_v2_cpu_baseline_validation.md) and [training protocol](docs/amlsim_v2_cpu_training_protocol.md).
- **GraphSAGE:** a two-layer directed PyTorch Geometric training pipeline, safe train/validation-only Kaggle bundle builder, notebook preflight, and CPU smoke tests are implemented. The full AMLSim experiment has not been run. FastAPI and React are not implemented. Future GPU training must use free Kaggle Notebooks or the free Colab tier only.

The AMLSim `isFraud` label is provisional and its generator semantics have unresolved questions. Validation performance is exploratory synthetic-benchmark performance, not real-world AML evidence. Review the [label semantics](docs/amlsim-label-semantics.md), [prediction task specification](docs/amlsim_prediction_task_specification.md), and [benchmark v2 protocol](docs/amlsim_benchmark_v2_protocol.md) before extending experiments.

## Dataset separation and privacy

SynthAML and AMLSim have different data schemas and units of analysis. Their labels and features must stay in separate pipelines unless a justified method and explicit evaluation support combining them. Do not claim cross-dataset generalization without measuring it.

The SynthAML file, AMLSim archives, prepared transaction data, split manifests, and trained models are local artifacts. They are excluded from Git by `.gitignore`. SynthAML is synthetic data, not actual customer banking records. Check dataset terms and access restrictions before sharing data or derived artifacts.

## Architecture

```text
data/                  local-only source and prepared datasets (ignored by Git)
src/graph/             AMLSim preparation, split, feature, and CPU baseline code
tests/                 synthetic-fixture unit and integrity tests
docs/                  dataset semantics, protocols, and methodology
reports/               audit reports and validation-only benchmark summary
models/                local fitted pipelines and run metadata (ignored by Git)
```

The AMLSim CPU baseline reads the 19 v2 primary features. It excludes `fraudStep` and the four experimental repetition features. Preprocessing is fitted on training rows; validation is used for candidate and threshold selection. The community-held-out v2 split is a separate stress test and is not edge-disjoint. See the [v2 benchmark protocol](docs/amlsim_benchmark_v2_protocol.md) for the exact boundaries.

The first GNN pipeline uses the same v2 primary features/split and a directed transaction multigraph. It keeps repeated transactions, aggregates inbound and outbound neighborhoods separately, and trains transductively without test labels. See the [GraphSAGE protocol](docs/amlsim_graphsage_training_protocol.md) and [Kaggle setup](docs/kaggle_graphsage_setup.md). The full training experiment remains pending.

## Setup

Use Python 3.10 or newer. Install CPU dependencies in an isolated environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For the GraphSAGE model and its CPU tests, use the pinned optional pair in `requirements-gnn.txt`. Review the [GraphSAGE runtime instructions](docs/amlsim_graphsage_training_protocol.md) for CPU-wheel setup and Kaggle installation; preserve Kaggle's CUDA-enabled PyTorch build.

The data files are not installed or downloaded by these commands. Place or prepare the project-authorized local data separately and preserve the existing SynthAML and AMLSim files.

## Tests and baseline run

Run all project AMLSim tests:

```powershell
python -m unittest discover -s tests -p "test_amlsim*.py" -v
```

Run the v2 CPU baseline after the local benchmark v2 artifacts are present:

```powershell
python src/graph/train_amlsim_v2_cpu.py
```

The training script refuses to overwrite its default output directory or report. Fitted pipelines and validation artifacts are written under ignored `models/`; the summary report is written under `reports/`. It does not access test labels or produce test predictions or scores.

## Reproducibility and limitations

The v2 split and model random seeds are recorded in manifests and model metadata. The baseline configuration, training-fitted preprocessing parameters, selected candidate metrics, validation predictions, software versions, and input digests are saved with the run. Validation is used for selection, so its reported performance is not an unbiased final estimate. A future final test evaluation must be declared separately after protocol and model selection are frozen.

AMLSim is synthetic. Its account labels and event timing have documented uncertainties. The current baseline is static and transductive over a complete simulated graph, so it does not measure future-period prediction, unseen-graph performance, or production AML capability.
