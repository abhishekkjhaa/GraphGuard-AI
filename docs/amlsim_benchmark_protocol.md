# AMLSim static benchmark preparation protocol

**Protocol version:** 1
**Status:** data/split/feature preparation only. Model training has not been run.
**Scope:** project-owned prepared copy of `20K_fanin200cycle200.tgz`; the SynthAML pipeline is separate.

## Purpose and target boundary

This protocol creates artifacts for an exploratory **static, transductive account-level classification** benchmark against `isFraud`. The label remains provisional: the archive reports 1,803 positive accounts while `nodes.csv` contains 1,804, and exact archive-specific SAR/pattern semantics remain unresolved. Results, if training is later authorized, can only describe this synthetic sample and cannot establish real-world AML performance.

`fraudStep` is excluded completely. It is not read by either benchmark script. Labels are not included in the feature table. Account IDs are retained only as a row/join key and are not features. No transaction-level prediction target or event-onset labels are produced.

## Files and reproducible commands

From the GraphGuard project root, using Python 3.11 and the installed NetworkX dependency:

```powershell
python src/graph/create_amlsim_splits.py --seed 42
python src/graph/build_amlsim_features.py
python -m unittest discover -s tests -p "test_amlsim_benchmark.py" -v
```

The split command writes versioned artifacts into the new `data/processed/amlsim/benchmark_v1/` directory:

- `stratified_split_manifest_v1.json`: exact node IDs assigned to train, validation, and test, class counts, ratios, seed, input hashes, and an assignment hash.
- `community_split_manifest_v1.json`: exact assignments and community memberships for the graph-aware stress test, plus detector/allocation details.

The feature command writes:

- `account_features_v1.csv`: one row per account; `nodeid` join key followed by 23 feature columns; no target column.
- `feature_schema_v1.json`: versioned descriptions, sources, availability, exclusions, duplicate policy, and hashes of the two safe inputs.

Writes are atomic and idempotent: a rerun with identical bytes succeeds; a run that would replace a different existing artifact fails. This avoids silently overwriting prior benchmark files. To intentionally revise an artifact, use a new versioned output location or review and move the prior project-owned artifact first. Source data and prior reports are never overwritten.

## Deterministic stratified split

The static split is **60% train / 20% validation / 20% test**, stratified independently within binary `isFraud` classes. IDs are ordered per class by a seed-keyed SHA-256 digest, avoiding a dependency on process-level random state. Largest-remainder allocation gives exact requested class quotas up to integer rounding. Seed defaults to 42 and is recorded.

The manifest stores exact sorted IDs under `node_ids_by_split`, not one label-bearing row per account. It records per-split negative/positive counts, ratios, data hashes, and a digest of the assignment mapping. Validation enforces:

1. Every source account occurs exactly once across the three ID lists.
2. No list contains duplicate IDs; lists are pairwise disjoint.
3. The union is the full labeled node set.
4. Per-class split counts match the deterministic largest-remainder quotas.
5. The assignment hash and source file hashes are available for reproduction.

This is a node-level label holdout on one terminal graph. It is transductive: permitted graph topology and unlabeled account features may be visible for all partitions, while only train labels may be exposed during fitting. It is not a temporal, unseen-graph, or independent-community estimate. Graph dependence and possible optimism are documented in the modelling feasibility review.

### Training-label masking

`mask_labels_for_training(labels, assignments)` returns a mapping for all nodes where values are integers only for training nodes and `None` for validation and test nodes. Training code must consume this masked mapping, not the unmasked `node_labels.csv`. Validation labels may be opened only by a separate evaluation/selection path; test labels only for final evaluation. The manifest stores counts and memberships but no per-node target values. The helper deliberately makes accidental validation/test label use visible in tests.

## Graph-aware community-held-out split

Community detection is label-blind and receives only the account ID set plus edge endpoints. It constructs a simple undirected topology view from the unique unordered endpoint pairs in the transaction file. Transaction multiplicity, amount, and time are ignored by the detector; isolates are retained. Louvain modularity uses NetworkX, resolution 1.0, and the recorded seed. This view is only for grouping; it does not replace or modify the source transaction graph.

After communities are fixed, a deterministic greedy group allocator balances whole-community sizes and positive counts toward the same 60/20/20 targets. This **post-detection assignment uses labels for approximate class balance**, but labels are not supplied to Louvain and communities are never divided. The manifest clearly records this distinction, actual class counts, group memberships, seed, and NetworkX version. Exact stratification is not promised because community sizes are indivisible.

The active final transaction graph has one weakly connected component, so component holdout is not a useful class-balanced split. Community holdout is a sensitivity/stress test on the same graph; it is not proof of unseen-graph generalization and detected communities need not match injected AMLSim patterns. The default GNN input graph for this stress-test still requires an explicit inference-edge policy before training; if boundary edges are masked, report their count and treat that as a different estimand.

## Feature pipeline and leakage audit

The feature builder deliberately reads only `node_features.csv` (which must have exactly `nodeid,init_balance`) and `transactions.csv` (`sourceNodeId,targetNodeId,value,time`). It does not open `nodes.csv`, `node_labels.csv`, metadata, split assignments, `fraudStep`, or any pattern-membership output. If a caller provides `isFraud` or `fraudStep` in the node-feature records, the builder rejects the input. The output `nodeid` is a join key and must be dropped before a model matrix is formed.

| Feature group | Columns | Computation and availability | Leakage assessment |
| --- | --- | --- | --- |
| Account attribute | `init_balance` | Prepared node feature; available as a terminal sample attribute. Simulator meaning is not established. | Not target-derived in the inspected schema; keep meaning provisional. |
| Event counts / degree | `in_tx_count`, `out_tx_count`, `total_tx_count` | Counts transaction rows by direction in the complete terminal graph; self-loop contributes once in and once out. | No labels used. Uses all steps, so not valid for early detection. |
| Counterparties | `in_unique_counterparties`, `out_unique_counterparties`, `unique_counterparties`, `reciprocal_counterparties` | Distinct endpoint sets; self is excluded from counterparty sets. Reciprocal means at least one observed edge each way. | No labels used; terminal topology only. |
| Amount / flow | `in_value_sum`, `out_value_sum`, `in_value_mean`, `out_value_mean`, `net_inflow` | Aggregates numeric `value` across all terminal transaction rows; no amount transformation is fit in this pipeline. | No labels used; terminal history only. Do not infer real customer balances/flows. |
| Relative-step activity | `in_active_step_count`, `out_active_step_count`, `active_step_count`, `first_seen_step`, `last_seen_step` | Distinct observed integer `time` values and extrema. Isolates use `-1` for first/last and 0 for counts. | No `fraudStep` or label used. `time` is relative simulation step with no calendar mapping; terminal-only, not onset. |
| Repetition | `self_loop_count`, `repeated_in_pair_rows`, `repeated_out_pair_rows`, `exact_duplicate_in_rows`, `exact_duplicate_out_rows` | Self-loop row count; pair-row excess beyond first; typed exact signature excess beyond first, attributed in/out to endpoints. | No labels used. Observed duplicate rows can amplify signals; compare multiplicity/deduplicated graph variants before attributing gain to structure. |

Every output feature is explicitly marked `target_derived: false` in the schema. `fraudStep`, `isFraud`, IDs-as-predictors, metadata label counts, and unavailable pattern membership are listed as excluded. The schema marks edge-aggregated features as available only at the terminal static snapshot. Learned imputation, scaling, clipping, feature selection, and calibration are not performed here; if later used, fit them on training nodes only and apply unchanged to validation/test.

### Feature implementation details

- `total_tx_count = in_tx_count + out_tx_count`; this counts self-loop rows twice in total incident degree, matching the two endpoint incidences.
- Unique counterparty features use distinct non-self endpoints. Self-loop counts are a separate feature.
- Means are zero for accounts with no corresponding rows; sums and counts are also zero for isolates.
- Repeated pair-row features count each row after the first for an ordered source-target pair. In/out versions attribute the excess to source/target accounts, respectively.
- Exact-duplicate features use the observed raw value/time text along with source/target, consistent with the transaction-row audit definition.
- First/last step are observed transaction extrema, not `fraudStep`, fraud onset, or dates.
- No normalization or learned transform is fitted while building the file.

## Tests and completion checks

`tests/test_amlsim_benchmark.py` uses small in-memory fixtures and verifies deterministic/stratified allocation, manifest exclusivity and exhaustiveness, missing-node rejection, validation/test label masking, label-blind deterministic Louvain detection, whole-community assignment, feature aggregate correctness, schema completeness, and rejection of label/fraudStep columns and invalid endpoints/numerics. Tests do not train models and do not mutate supplied datasets.

Before training, additionally inspect generated manifests and output hashes, confirm actual community class counts are usable, freeze the allowed input graph for each estimand, and resolve whether provisional `isFraud` is acceptable as the static exploratory target. Do not interpret the static terminal features as point-in-time signals or the synthetic benchmark as real-world AML evidence.
