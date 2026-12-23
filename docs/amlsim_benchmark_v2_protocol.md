# AMLSim benchmark v2 protocol

**Version:** 2
**Status:** prepared and evaluated with CPU tabular baselines using train/validation data only; the primary test holdout remains unopened.
**Dataset:** prepared IBM AMLSim `20K_fanin200cycle200` sample only.

## Purpose

V2 follows the pre-training audit. The primary feature file excludes four repetition features that showed unusually strong positive-label association in the v1 audit. Those columns remain available only in a separate experimental sensitivity file. The target remains provisional `isFraud`; the unresolved metadata count and generator semantics still limit interpretation. This protocol is not a temporal task and cannot establish real-world AML performance.

`benchmark_v1/` and all previous artifacts are preserved. V2 outputs live in the separate `data/processed/amlsim/benchmark_v2/` directory.

## Artifacts

- `primary_account_features_v2.csv`: `nodeid` join key plus 19 primary numeric features. The key must not enter a model matrix.
- `experimental_repetition_features_v2.csv`: `nodeid` plus four quarantined features, intended only for an explicitly named later ablation.
- `feature_schema_v2.json`: complete definitions, group membership, prediction-time availability, excluded fields, proxy notes, preprocessing rule and input hashes.
- `stratified_split_manifest_v2.json`: seed 2027; exact primary train/validation/test node IDs, class counts captured during split generation, assignment digest and input hashes. It contains no per-node label array.
- `community_split_manifest_v2.json`: detected community memberships, whole-group assignments, generation details and edge-boundary counts. It contains aggregate generation-time class counts, not per-node labels.

## Feature groups

### Primary (19 features)

`init_balance`; `in_tx_count`, `out_tx_count`, `total_tx_count`; `in_unique_counterparties`, `out_unique_counterparties`, `unique_counterparties`; `in_value_sum`, `out_value_sum`, `in_value_mean`, `out_value_mean`, `net_inflow`; `in_active_step_count`, `out_active_step_count`, `active_step_count`; `first_seen_step`, `last_seen_step`; `reciprocal_counterparties`; `self_loop_count`.

These are direct account attributes and graph/transaction aggregates. No target or `fraudStep` field is used. Indirect simulator-pattern association remains possible for every graph-derived feature because the label provenance is unresolved. They use the full terminal graph and are permitted only under the static transductive estimand described below.

### Experimental proxy sensitivity (4 features)

`repeated_in_pair_rows`, `repeated_out_pair_rows`, `exact_duplicate_in_rows`, `exact_duplicate_out_rows` are not in the primary CSV. They are held in `experimental_repetition_features_v2.csv` for a later, explicitly disclosed ablation after model and holdout policy review. Their retention does not imply they are safe predictors; the v1 audit found them nonzero only for some positive-labelled accounts and zero for all negative-labelled accounts in that sample.

The feature builder reads only prepared `node_features.csv` with `nodeid,init_balance` and `transactions.csv` with endpoints, value and relative simulation step. It does not open `nodes.csv`, `node_labels.csv`, `fraudStep`, metadata or labels. It applies no scaling, imputation, clipping or learned transform. Isolate zeros are structural no-activity values, not imputed values.

## Primary split and estimand

The primary benchmark is a deterministic **60/20/20 stratified node split** with seed 2027. Class-specific quotas use largest-remainder allocation; IDs are ordered by seed-keyed SHA-256. The generator validates class quotas and membership before it writes the primary manifest. IDs are stored in the three partition lists; the manifest assignment digest can be verified using IDs alone.

The task is static, terminal and transductive. The complete terminal transaction graph and label-free node/edge features may be visible as input context. Only training labels can be used in fitting. This estimates within-this-graph interpolation under provisional labels; it does not estimate future-period, unseen-graph, or real-world performance.

## Community-held-out stress test

Louvain community detection is label-blind: it receives all account IDs and unique unordered endpoint pairs in a simple undirected graph. Amount, time, transaction multiplicity and labels are excluded from community detection. After communities are fixed, labels are used by a deterministic greedy allocator to balance whole community groups approximately across train/validation/test. This is label-aware group allocation, not label-aware community detection.

**This split is not edge-disjoint.** The v2 community manifest groups node labels by detected community and records cross-partition edges, but does not mask those edges. Do not describe it as an edge-disjoint or independent-subgraph benchmark. Before a future GNN stress test, explicitly define which cross-partition unlabeled edges and full-graph features are visible at training and inference. If boundary edges are masked, report the changed graph and edge count as a different estimand. Detected communities are not AMLSim pattern IDs.

## Exact test-label access boundary

1. V2 primary and experimental feature artifacts are built **before the v2 split exists** and the feature builder never reads labels.
2. During one-time split generation, `node_labels.csv` is read only to create the deterministic stratified membership, produce the community group allocation, and validate/write aggregate class counts. No model, feature, preprocessing or hyperparameter decision is made from test labels.
3. Community manifest is written first. The primary stratified manifest is written last. Its exact node IDs and aggregate counts are generation records; it contains no per-account target values.
4. After the primary manifest is written, the generator clears the in-memory labels and exits. It does not reopen labels. If the v2 primary manifest already exists, the CLI raises before reading `node_labels.csv`; do not rerun split generation against a sealed holdout.
5. The v2 integrity tests use synthetic fixtures and do not inspect primary test labels. The CPU baseline reads only train/validation IDs from the manifest and only their feature rows and label values. Its label reader scans lines to identify IDs but does not split, convert, retain, count, hash, or validate test target fields. It does not inspect primary test class counts.
6. CPU baseline code exists in `src/graph/train_amlsim_v2_cpu.py`. It fits preprocessing and estimators on training rows and uses validation data only for candidate and threshold selection. Test target values do not enter feature selection, preprocessing, fitting, early stopping, threshold selection, hyperparameter selection, or model choice. The source CSV is scanned by ID, so this is an application-level boundary rather than an OS-level guarantee that test bytes are inaccessible. A final test evaluation may be done only in a separately declared step after model and protocol freeze. See `docs/amlsim_v2_cpu_training_protocol.md` for implementation details and `reports/amlsim_v2_cpu_baseline_validation.md` for validation-only results.

This is a code/process boundary, not an operating-system security boundary: the original `node_labels.csv` remains locally readable. Future training code must not load it directly. Do not claim access control beyond the refusal-to-rerun guard and the tested mask helper.

## Preprocessing rule

The current v2 features are raw deterministic aggregates. Any future learned imputer, scaler, clipping rule, feature selection or calibration must be fit using training rows only, then frozen and applied identically to validation and test. Test labels and test feature distributions must not influence those choices. Validation labels are for model selection only, not gradient fitting. Test labels stay untouched until final evaluation.

## Reproducible commands

From project root:

```powershell
python src/graph/build_amlsim_v2_features.py
python src/graph/create_amlsim_v2_splits.py --seed 2027
python -m unittest discover -s tests -p "test_amlsim_benchmark_v2.py" -v
```

Run feature creation before split creation. The v2 split command is intentionally one-shot: once `stratified_split_manifest_v2.json` exists, it fails before opening any labels. V2 outputs are idempotent only before that primary manifest is sealed; create a separately reviewed version for any future split change. No model training is part of these commands.
