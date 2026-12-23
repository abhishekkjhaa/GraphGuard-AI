# Dataset architecture and AMLSim readiness

## Why the pipelines are separate

SynthAML is a pre-aggregated alert table with an alert identifier, date, 56 numeric summary features, and `Outcome`. IBM AMLSim is a simulator that can produce accounts, directed transactions, and known typology/SAR structures. The datasets therefore differ in schema, prediction unit, event granularity, and label semantics. A shared product can present both analyses, but one dataset's target or features must not be treated as the other dataset's labels or records.

### SynthAML path

- Source retained at `data/full_merged.parquet`.
- Planned package boundary: `src/synthaml/` for schema checks, leakage-safe feature transforms, alert models, and evaluation.
- Date is reserved for chronological splitting, `AlertID` is an identifier, and `Outcome` is the supervised target.
- Report class counts, PR-AUC, threshold metrics, confusion matrix, and false-positive rate on a date-disjoint evaluation.

### AMLSim path

- Official source checkout: `data/raw/amlsim/`; this directory currently contains upstream code/configs and three small compressed example bundles, not a GraphGuard-generated dataset.
- Planned raw data location: `data/processed/amlsim/` for a project-generated sample; leave the upstream checkout unchanged.
- Planned package boundary: `src/amlsim/` for independent schema validation, transaction ingestion, account/edge construction, point-in-time graph features, graph models, and account/network evaluation.
- Preserve account IDs as graph identifiers only. Validate that each transaction's sender and recipient exists or document how orphan endpoints are handled. Retain event time, direction, amount, and typology/SAR label semantics.
- Construct temporal graphs using only edges available by each prediction cutoff. Exclude future transactions and any labels that would not be known at that time. Split by time and report account and/or transaction metrics according to a clearly stated prediction unit.
- Use NetworkX for inspection and deterministic graph construction. Introduce PyTorch Geometric as an optional graph training dependency after sample size and memory needs are measured. Compare GraphSAGE and GAT under the same split and input availability. Kaggle free GPU is primary; Colab free tier is backup. Do not install or configure these frameworks as part of source checkout inspection.

## Never mix evaluation domains implicitly

Do not concatenate SynthAML rows with AMLSim accounts or transactions. Do not map `Report` to SAR, alert, or transaction labels without authoritative semantics and an explicit mapping study. Do not reuse features that have different definitions across datasets. Keep model artifacts, schemas, preprocessing, splits, metrics, and reports in dataset-specific directories. Cross-dataset generalization is a separate research question and must be measured with an explicit train/test direction and valid mapping; otherwise make no such claim.

## Clone and dependency findings

- Remote: `https://github.com/IBM-Labs/AMLSim.git`
- Branch: `master`
- Commit inspected: `7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca`
- Git worktree: clean following clone.
- Upstream README lists Python 3.7, Java 8, `networkx==1.11`, matplotlib, pygraphviz, powerlaw, python-dateutil, and Faker in `requirements.txt`; Java dependency jars/build requirements are also documented.
- Host check: Python 3.11.4, NetworkX 3.6.1; `numpy`, `matplotlib`, and `python-dateutil` are installed; `pygraphviz`, `powerlaw`, and Faker are absent. Java 21 is present, Maven is not on PATH, and the `jars/` directory contains only its README. The AMLSim environment is therefore not verified as runnable.
- No dependency install, simulator launch, archive extraction, transaction generation, or model training was performed.

## Smallest checked-in configuration

`paramFiles/small_banks/conf.json` is the smallest complete config found and references three account groups of 100 each. `paramFiles/small8`, `small16`, and `small32` are smaller account-parameter bundles but lack complete `conf.json` files, so they are not drop-in runnable configurations. `paramFiles/conf_sample.json` uses the 1K parameter folder. The first controlled project run should use the 300-account complete config only after an isolated compatible runtime and project-owned output location are ready. Preserve all upstream files; copy a config to a separate project config path before any modification.

The repository also ships `sample/20K_cycle200.tgz`, `20K_fanin200.tgz`, and `20K_fanin200cycle200.tgz` (about 1.2–1.3 MB each). They were not extracted or used.

## Preflight before generation

- [ ] Confirm source and data license/attribution and record origin and commit.
- [ ] Confirm a project-owned copied configuration, exact account/transaction scope, and expected storage/memory.
- [ ] Confirm a compatible isolated runtime without changing the upstream repository.
- [ ] Confirm output paths do not point into `data/raw/amlsim/` or overlap SynthAML data.
- [ ] Validate account/transaction schema, labels, time semantics, referential integrity, and hashes after a small approved run.
- [ ] Establish point-in-time graph features and leakage-safe train/validation/test cutoffs before any AMLSim model training.
- [ ] Keep PyTorch Geometric, GraphSAGE, and GAT optional until graph size and GPU need are measured.
