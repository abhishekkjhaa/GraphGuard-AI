# AMLSim pre-training benchmark audit

**Audit scope:** static AMLSim benchmark artifacts only; no model was trained and no existing benchmark manifest or dataset was modified.
**Decision:** feature code has no direct target/`fraudStep` input path, but four repetition features are unusually strong label proxies in the observed sample. A proxy-free benchmark cannot be certified from current generator evidence. The test labels have also been inspected for this audit, so they must not be presented later as an untouched blind test without a newly versioned holdout.

## 1. Artifacts and audit method

Reviewed [`build_amlsim_features.py`](../src/graph/build_amlsim_features.py), [`create_amlsim_splits.py`](../src/graph/create_amlsim_splits.py), the generated feature schema and CSV, both versioned split manifests, the protocol, and the existing unit tests. Recomputed every feature formula independently from the prepared `node_features.csv` and `transactions.csv`, then compared against the 20,000 emitted rows. The audit also read `node_labels.csv` to quantify possible label proxies; it did not train, tune, or select a model.

The compressed source archive SHA-256 remains `f187bc5784223cdee137ac603164f7183fd58f114090f39e2a12543b6bf48319`. Data and manifests were read only. Duplicate sensitivity was calculated from an in-memory filtered copy; no rows were deleted from project data.

## 2. Feature definitions and terminal availability

There are **23 numeric features** plus `nodeid` as a join key (not a model feature). The pipeline itself opens only the prepared `node_features.csv` with exact columns `nodeid,init_balance` and `transactions.csv` with endpoint/value/time fields. It does not open `nodes.csv`, `node_labels.csv`, metadata, `fraudStep`, or a pattern-membership file. `nodeid` is not included in `FEATURES` and must be dropped before model input. All edge-derived fields below use the **complete terminal graph**.

| Feature | Actual calculation | Missing | Zero count | Min–max | Median | P99 | Skew |
|---|---|---|---|---|---|---|---|
| `init_balance` | Prepared node_features.csv value, unchanged. | 0 | 0 | 100–599.9 | 250.3 | 590.2 | 0.636 |
| `in_tx_count` | Count of rows with targetNodeId = account. | 0 | 193 | 0–173 | 4 | 34 | 8.292 |
| `out_tx_count` | Count of rows with sourceNodeId = account. | 0 | 20 | 0–209 | 5 | 17 | 15.118 |
| `total_tx_count` | in_tx_count + out_tx_count; self-loop contributes once to each. | 0 | 20 | 0–375 | 10 | 43 | 12.721 |
| `in_unique_counterparties` | Count of distinct source IDs on incoming rows, excluding self. | 0 | 193 | 0–172 | 4 | 33 | 8.587 |
| `out_unique_counterparties` | Count of distinct target IDs on outgoing rows, excluding self. | 0 | 21 | 0–203 | 5 | 17 | 15.663 |
| `unique_counterparties` | Cardinality of union of distinct incoming and outgoing non-self endpoints. | 0 | 20 | 0–372 | 10 | 40 | 13.139 |
| `in_value_sum` | Sum(value) over incoming rows; 0 if none. | 0 | 193 | 0–5.14e+04 | 1249 | 9287 | 8.463 |
| `out_value_sum` | Sum(value) over outgoing rows; 0 if none. | 0 | 20 | 0–7.008e+04 | 1251 | 6987 | 12.738 |
| `in_value_mean` | in_value_sum / in_tx_count; 0 if count is 0. | 0 | 193 | 0–599.5 | 278.6 | 493.7 | 0.008 |
| `out_value_mean` | out_value_sum / out_tx_count; 0 if count is 0. | 0 | 20 | 0–599.9 | 242.6 | 589.9 | 0.648 |
| `net_inflow` | in_value_sum - out_value_sum. | 0 | 20 | -3.371e+04–2.519e+04 | -78 | 7364 | 2.310 |
| `in_active_step_count` | Number of distinct time values among incoming rows. | 0 | 193 | 0–84 | 4 | 28 | 5.290 |
| `out_active_step_count` | Number of distinct time values among outgoing rows. | 0 | 20 | 0–102 | 5 | 17 | 11.982 |
| `active_step_count` | Number of distinct time values across all incident rows. | 0 | 20 | 0–127 | 9 | 34 | 5.872 |
| `first_seen_step` | Minimum time over incident rows; -1 for isolates. | 0 | 0 | -1–123 | 29 | 78 | 0.748 |
| `last_seen_step` | Maximum time over incident rows; -1 for isolates. | 0 | 0 | -1–149 | 120 | 148 | -0.997 |
| `reciprocal_counterparties` | Size of intersection(incoming non-self neighbors, outgoing non-self neighbors). | 0 | 19529 | 0–5 | 0 | 1 | 9.679 |
| `self_loop_count` | Count of rows where sourceNodeId = targetNodeId = account. | 0 | 19985 | 0–1 | 0 | 0 | 36.474 |
| `repeated_in_pair_rows` | Incoming event rows after the first row for each ordered source-target pair. | 0 | 19373 | 0–15 | 0 | 5 | 8.731 |
| `repeated_out_pair_rows` | Outgoing event rows after the first row for each ordered source-target pair. | 0 | 19133 | 0–19 | 0 | 5 | 5.980 |
| `exact_duplicate_in_rows` | Incoming rows after first occurrence of raw (source,target,value,time) signature. | 0 | 19513 | 0–12 | 0 | 4 | 8.794 |
| `exact_duplicate_out_rows` | Outgoing rows after first occurrence of raw (source,target,value,time) signature. | 0 | 19471 | 0–12 | 0 | 4 | 7.257 |


Skew is the population standardized third central moment. All feature columns have **0 missing/non-finite values** and **0 zero-variance columns**. `first_seen_step`/`last_seen_step` use `-1` for isolates; other no-activity aggregates are structurally zero. Highly skewed count, repetition, and sum columns may need a train-fitted transform later. No transform is applied in the generated table.

### Why complete-graph features are permitted here

The estimand is an account label on a fully observed terminal graph. Under that explicitly static transductive assumption, topology and transaction history for all accounts can be present as unlabeled input context. That makes the following terminal-derived features admissible for this benchmark only: all transaction counts, neighbor counts, amount sums/means/net flow, active-step counts, first/last observed step, reciprocity, self-loops, pair repetition, and exact-duplicate counts. `init_balance` is the prepared account attribute.

This permission does **not** transfer to early detection or point-in-time classification: edges after a cutoff, terminal degree/centrality, full-history amounts, and terminal first/last activity would be future information there. `time` is relative simulation step, not a calendar unit. `first_seen_step` is derived from transaction `time`, not from the unverified `fraudStep` column, but remains a potential construction/timing proxy.

## 3. Target-leakage and proxy assessment

### Direct computational leakage

- **No feature calculation reads `isFraud`, `fraudStep`, label counts, community assignments, or labels of neighboring accounts.** The builder API accepts only safe node features and transaction rows; its node-feature reader requires exactly `nodeid,init_balance` and rejects extra target/onset fields.
- The target is not emitted in `account_features_v1.csv`; the output has 24 columns including the join key and 23 numeric features.
- There is no direct label propagation or per-node label-derived aggregate in the feature code.
- Community detection is called with IDs and endpoints only. The later deterministic group allocator reads labels to approximate class balance; this affects partition allocation only, not feature values or Louvain community detection. Manifests store assignments, community membership and aggregate class counts, not one target value per node.

### Hidden-proxy risk found in the data

Absence of a direct code path does **not** establish absence of a proxy. Full-sample Pearson correlation with the provisional label and positive-feature incidence are audit diagnostics, not model results:

| Feature | Pearson r with isFraud | Negative accounts with value > 0 | Positive accounts with value > 0 | Positive mean | Negative mean |
|---|---|---|---|---|---|
| `repeated_in_pair_rows` | +0.4707 | 0/18,196 (0.00%) | 627/1,804 (34.76%) | 1.783 | 0.000 |
| `repeated_out_pair_rows` | +0.6166 | 0/18,196 (0.00%) | 867/1,804 (48.06%) | 1.783 | 0.000 |
| `exact_duplicate_in_rows` | +0.4461 | 0/18,196 (0.00%) | 487/1,804 (27.00%) | 0.933 | 0.000 |
| `exact_duplicate_out_rows` | +0.4816 | 0/18,196 (0.00%) | 529/1,804 (29.32%) | 0.933 | 0.000 |
| `reciprocal_counterparties` | +0.3959 | 48/18,196 (0.26%) | 423/1,804 (23.45%) | 0.309 | 0.003 |
| `first_seen_step` | -0.0514 | 18,176/18,196 (99.89%) | 1,804/1,804 (100.00%) | 29.006 | 31.917 |
| `last_seen_step` | +0.1475 | 18,176/18,196 (99.89%) | 1,804/1,804 (100.00%) | 126.778 | 116.476 |
| `init_balance` | +0.0113 | 18,196/18,196 (100.00%) | 1,804/1,804 (100.00%) | 285.012 | 279.555 |


Most concerning, all four row-repetition features are nonzero for **zero of 18,196 negatives**, but nonzero for 627–867 of 1,804 positives. For example, `repeated_out_pair_rows > 0` occurs for 867 positives and no negatives; `exact_duplicate_out_rows > 0` occurs for 529 positives and no negatives. These features are computed from edges rather than labels, so this is not proof of direct target leakage. It is, however, strong evidence that repeated transaction structure is a near-direct **candidate proxy for the simulator’s positive-pattern membership**. `reciprocal_counterparties` is also sharply associated (423/1,804 positives versus 48/18,196 negatives). AMLSim label semantics and generator provenance remain unresolved, so these signals cannot be cleared as harmless.

Recommendation: quarantine the four pair/exact-duplicate features as a separate **pattern-artifact/proxy sensitivity** group, not part of a claimed proxy-free primary feature set, until their generator relationship is established. Keep reciprocity and other topology features in a separately reported structural ablation. Do not describe any observed association as fraud performance.

**Holdout hygiene consequence:** the full-label proxy audit above inspected labels across the current train, validation, and test memberships. No training or hyperparameter search occurred, but the current test partition is no longer an unopened holdout for future model design. The existing manifests were preserved. Before reporting any later benchmark as a final blind test, create and document a new versioned final holdout (or use an independently generated sample); do not use current test metrics as confirmatory results after feature decisions informed by this audit.

## 4. Feature distributions and redundancy

The emitted data has 20,000 accounts; no feature has zero variance. `init_balance` ranges `100.04–599.92` and has moderate right skew (0.636). Count and aggregate tails are long: maximum `total_tx_count` is 375 (skew 12.72); maximum `in_value_sum` is 51397.40; maximum `out_value_sum` is 70082.00. `reciprocal_counterparties` is zero on 19,529 nodes and `self_loop_count` is zero on 19,985. Repetition features are sparse: exact duplicate in/out counts are zero on 19,513 / 19,471 accounts.

Pearson pairs with absolute correlation at least 0.90 (computed over all accounts):

| Feature A | Feature B | Pearson r |
|---|---|---|
| `total_tx_count` | `unique_counterparties` | 0.9919 |
| `out_tx_count` | `out_unique_counterparties` | 0.9908 |
| `in_tx_count` | `in_unique_counterparties` | 0.9899 |
| `in_unique_counterparties` | `in_value_sum` | 0.9871 |
| `init_balance` | `out_value_mean` | 0.9804 |
| `in_tx_count` | `in_value_sum` | 0.9758 |
| `in_unique_counterparties` | `in_active_step_count` | 0.9739 |
| `out_unique_counterparties` | `out_active_step_count` | 0.9716 |
| `in_tx_count` | `in_active_step_count` | 0.9703 |
| `out_tx_count` | `out_active_step_count` | 0.9666 |
| `in_value_sum` | `in_active_step_count` | 0.9606 |
| `unique_counterparties` | `active_step_count` | 0.9382 |
| `total_tx_count` | `active_step_count` | 0.9367 |
| `in_tx_count` | `total_tx_count` | 0.9276 |
| `in_unique_counterparties` | `unique_counterparties` | 0.9265 |
| `total_tx_count` | `in_unique_counterparties` | 0.9232 |
| `unique_counterparties` | `in_value_sum` | 0.9165 |
| `in_tx_count` | `unique_counterparties` | 0.9160 |
| `total_tx_count` | `in_value_sum` | 0.9119 |
| `in_active_step_count` | `active_step_count` | 0.9092 |


This reveals redundant representations of activity and amount volume: `total_tx_count` versus unique counterparties, event counts versus unique neighbors, and active-step counts versus counts. `init_balance` and `out_value_mean` are also highly correlated. This is feature redundancy, not itself target leakage. Later, compare grouped ablations; for linear models, consider collinearity-aware regularization or a predeclared reduced feature set. Any learned transform/scaler still belongs inside training-only fitting.

## 5. Exact-duplicate transaction sensitivity

There are 1,684 exact duplicate excess rows among 120,558 rows (1.397%). A temporary in-memory comparison removed those excess copies and rebuilt features; the prepared transaction file and feature artifact were not changed. At least one feature changed for **744 accounts (3.72%)**.

| Feature changed by exact-duplicate removal | Accounts affected | Mean absolute delta per all 20,000 accounts | Maximum absolute delta |
| --- | ---: | ---: | ---: |
| `in_tx_count` | 487 | 0.0842 | 12 |
| `out_tx_count` | 529 | 0.0842 | 12 |
| `total_tx_count` | 744 | 0.1684 | 19 |
| `in_value_sum` | 487 | 1.0903 | 143.24 |
| `out_value_sum` | 529 | 1.0903 | 190 |
| `in_value_mean` | 485 | 1.4281 | 179.183 |
| `out_value_mean` | 529 | 1.6446 | 210.887 |
| `net_inflow` | 682 | 1.0591 | 110.42 |
| `repeated_in_pair_rows` | 487 | 0.0842 | 12 |
| `repeated_out_pair_rows` | 529 | 0.0842 | 12 |
| `exact_duplicate_in_rows` | 487 | 0.0842 | 12 |
| `exact_duplicate_out_rows` | 529 | 0.0842 | 12 |

The duplicate rows account for 21,806.40 of 33,287,919.20 total transaction value (0.066%). Global amount contribution is small, but local distortion can be large: among affected accounts, removed copies are up to 66.7% of a node’s outgoing row count and 80.0% of its incoming row count; for value totals, the maximum local shares are 30.1% outgoing and 80.0% incoming. The repeated-row features are mechanically most sensitive and have the proxy issue above. Unique-counterparty counts, reciprocity, active-step counts, and first/last steps do not change when only exact copies are removed. Exact duplicate handling therefore does not dominate every feature globally, but can materially alter counts, amount aggregates, and some individual accounts.

The comparison does not remove distinct same-pair transactions that differ in value or time. A separate collapsed-pair sensitivity would change the graph much more and should be a named ablation, never an in-place cleanup.

## 6. Preprocessing, scaling, and imputation

The feature builder emits deterministic raw aggregates only. It performs **no scaling, learned transformation, clipping, feature selection, or imputation**. It rejects non-finite source numbers. Zero transaction aggregates are structural no-activity values, not estimates imputed from other accounts; isolates receive zero counts/sums/means/topology values and `-1` first/last steps. All emitted numeric values are finite.

A repository search of `src`, `notebooks`, `models`, and `tests` found no scaler/imputer fit path or model training implementation. Thus there is currently no evidence of preprocessing leakage—but there is also no implemented training pipeline to verify. The schema/protocol correctly require any future learned imputer, scaler, clipping threshold, feature selection, or calibration to be fit on training nodes only and then applied unchanged. This must be tested in the eventual trainer; it is not enforced by the current raw feature builder.

## 7. Training, validation, and test label access

The split helper returns a training label mapping with integer labels only for training IDs and `None` for validation/test IDs; unit tests verify this masking. Both manifests contain exact split IDs and aggregate class counts, but no per-node label values. No trainer or hyperparameter-selection implementation exists, and the original `node_labels.csv` remains locally readable. The masking function is a safe helper, not an access-control boundary; a future caller could bypass it by loading the raw file.

Correct future handling is:

- During gradient fitting, only train labels are exposed to the loss or any label-derived feature. Validation labels are masked from the training input.
- Hyperparameter/model selection may use validation labels **only to score predictions and select settings**; they cannot be used as features, message-passing labels, or training targets for the final fitting run unless a documented refit protocol explicitly moves the validation set into training and creates a new untouched test set.
- Test labels must stay out of preprocessing, features, graph construction, early stopping, threshold selection, and hyperparameter choice; open them only for the final evaluation.

Because no training or selection code exists, the requested runtime inaccessibility cannot yet be confirmed. The full-label proxy audit performed in this report additionally means the existing test set should not be treated as blind for future confirmatory results.

## 8. Community-held-out split review

Louvain saw only a simple undirected graph over unique endpoint pairs; amounts, times, labels, and transaction multiplicity were excluded. The recorded seed and NetworkX version support reproduction. It found 34 communities:

- 20 communities are singletons; all 20 are isolated accounts and all have negative labels.
- The other 14 communities range from 292 to 4,212 accounts. Each contains positives (49–315 each); none is positive-only.
- The group allocator placed 28 communities in train, 3 in validation, and 3 in test. Train includes all 20 isolated singleton groups; validation and test contain no isolates.
- Per split, community stress-test counts are train 1,053/11,697 positive/total, validation 381/4,058, and test 370/4,245. All three have positive and negative examples.

The manifest groups labels by community but **does not mask or remove edges crossing split boundaries**. In the full transaction table, 47,873 of 120,558 transaction rows (39.71%) cross assigned partitions; those rows cover 47,257 unique ordered pairs. The current manifest is therefore a community-grouped label split, not an edge-disjoint graph split. If a GNN or these terminal aggregate features are used for a strict community transfer stress test, a policy is required for boundary edges and features computed from them. Otherwise call it label-held-out community sensitivity with shared unlabeled graph context. Report that distinction and avoid a stronger structural-independence claim.

The community split has broad positive coverage but uneven group counts and no held-out isolates. It does not ensure groups correspond to AMLSim laundering patterns. Its 20 singleton isolates being train-only also means test metrics say nothing about isolate generalization.

## 9. Checks performed and recommendations

| Check | Result |
| --- | --- |
| Feature definitions/schema versus code | All 23 output features traced to explicit formulas and availability notes |
| Independent calculation | Recomputed 23 features for 20,000 accounts (460,000 values); **0 mismatches** against `account_features_v1.csv` |
| Direct target/onset access in feature builder | No `isFraud` or `fraudStep` input; exact node-feature schema rejects extra fields |
| Feature table | 20,000 unique account IDs, 23 numeric features, 0 missing/non-finite values, 0 zero-variance columns, no target/fraudStep columns |
| Stratified split | Disjoint/exhaustive and exact 60/20/20 totals; train 1,082 positives, validation 361, test 361 |
| Community split | 34 whole groups; 20 negative singleton isolates; all partitions have both classes; boundary edges not masked |
| Duplicate sensitivity | 1,684 exact copies; 744 accounts change at least one feature under in-memory dedup; source left intact |
| Preprocessing | No fitted scaler/imputer or trainer found; raw features only |
| Label masking | Unit-tested helper masks validation and test values; no training callsite exists to verify end-to-end isolation |
| Tests run | `python -m unittest discover -s tests -p "test_amlsim_benchmark.py" -v`: 11 tests passed |
| Training | Not run |

**Pre-training gate:** do not claim a proxy-free benchmark yet. Resolve the `isFraud`/pattern-generation semantics or isolate the repetition features as a disclosed artifact ablation. Freeze the training-only preprocessing path and a validation/test label access contract. Because this audit inspected all target labels for proxy checks, generate a new versioned untouched final holdout before any confirmatory performance report. Keep the current manifests unchanged as requested.
