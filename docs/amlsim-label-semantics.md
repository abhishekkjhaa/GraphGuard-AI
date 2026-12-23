# AMLSim 20K label semantics and temporal evaluation

## Scope and method

This review covers `data/raw/amlsim/sample/20K_fanin200cycle200.tgz` in place. The archive was read as a gzip tar stream; no member was extracted and no archive bytes were modified. No model training or dependency installation was performed. The inspected upstream checkout is IBM-Labs/AMLSim `master` at commit `7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca`.

## Evidence from the archive

`metadata.txt` says:

```text
nodes: 20,000 (1803 fraud nodes)
transactions: 120,558
patterns: 200 cycles and 200 fan-in
```

The observed CSV schemas are:

- `nodes.csv`: `nodeid,isFraud,init_balance,fraudStep`
- `transactions.csv`: `sourceNodeId,targetNodeId,value,time`

Directly counted from `nodes.csv`:

- 20,000 rows and 20,000 distinct `nodeid` values;
- 18,196 `isFraud=0` and **1,804 `isFraud=1`** rows;
- every non-fraud row has `fraudStep=-1`;
- among the 1,804 positive rows, 898 have a non-negative `fraudStep` and 906 have `fraudStep=-1`.

The 20 nodes with no incident transaction edge are all `isFraud=0`; all 1,804 positive nodes have at least one edge. Therefore the 1-node metadata/CSV count difference is not explained by a duplicate node ID or an isolated positive node. `metadata.txt` reports 1,803, while the CSV contains 1,804 unique positive node rows. The archive does not include a generation manifest or a per-pattern membership file that explains the discrepancy.

The transaction rows carry no transaction ID and no transaction-level fraud/SAR flag. `sourceNodeId` and `targetNodeId` are directed endpoints, `value` is an amount-like numeric field, and `time` is an integer in the observed range 1–149. The archive's `time` value has no accompanying base-date or interval mapping.

## What `isFraud` means

### Best-supported interpretation

`isFraud` is a binary **synthetic account/node ground-truth label**. The archive metadata calls the positive nodes “fraud nodes,” and the sample is described as containing 200 cycle and 200 fan-in patterns. The most plausible interpretation is that positive nodes are accounts assigned to the generated positive laundering/fraud patterns. It is not a transaction label and does not mean real-world confirmed crime.

### What upstream AMLSim establishes

AMLSim's official [Alerts and SARs documentation](https://github.com/IBM-Labs/AMLSim/wiki/Alerts-and-SARs) defines an alert as a group of accounts and transactions. A SAR is an alert with reported fraudulent transactions/accounts; all accounts in SAR transactions are flagged SAR, while accounts in false-alert-only or no alert transactions are non-SAR. The alert-pattern configuration's `is_sar` field selects SAR versus false-alert patterns.

The checked-in `master` source uses `isSAR` terminology rather than the archive's `isFraud` field. For example, the Java simulator loads an `IS_SAR` account field and sets an account's SAR flag; the Python log converter derives transaction `is_sar` from the simulator SAR ID. See [`AMLSim.java`](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/src/main/java/amlsim/AMLSim.java#L231) and [`convert_logs.py`](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/scripts/convert_logs.py#L763-L803). These sources support the general ground-truth pattern-membership interpretation, but do not prove that `isFraud` in this older archive is exactly equivalent to current `isSAR`.

The only `isFraud` implementation found in the checked-in Python source is under `scripts/obsolete/transaction_generator.py`. Its `add_aml_rule` docstring describes the argument as whether a transaction set is “fraud or alert.” However, that obsolete implementation subsequently assigns `isFraud=True` to every node in the subgraph without checking the argument at the assignment. This inconsistency and the `obsolete` status mean it is not reliable evidence for the exact semantics or lineage of these particular `.tgz` files.

**Conclusion:** use `nodes.csv.isFraud` only as a provisional retrospective account-level target, pending source provenance and count reconciliation. Do not call it an observed transaction label, a real-world fraud outcome, or a proven one-to-one alias for current AMLSim's SAR flag.

## What `fraudStep` means and availability

The field appears in the archive's `nodes.csv`, but a case-insensitive search of the checked-in AMLSim source, scripts, parameter files, sample text files, and README found no definition or use of `fraudStep`. The official docs and current master output schema inspected for this review also do not define it. Its name suggests a step associated with fraud, but that is not enough to establish whether it means pattern-entry time, first suspicious activity, detection time, or something else.

The values make it especially unsafe to interpret without provenance: 906 of the 1,804 positive accounts have `fraudStep=-1`, while all 18,196 negative accounts also have `-1`. The archive does not explain the positive accounts with the sentinel value.

It cannot be established that `fraudStep` would be available at prediction time. If it describes the onset or detection of a future fraud pattern, using it as an input would directly reveal outcome timing. **Exclude it from model features and graph node attributes** until the original generator/configuration and field definition prove otherwise. It may be considered for target-window construction only after its semantics are verified against authoritative pattern ground truth.

## Metadata discrepancy

The archive says 1,803 fraud nodes; `nodes.csv` has 1,804 unique positive labels. Node IDs are unique, and the extra positive account is not isolated. Current master does not contain an archive-specific writer for this `metadata.txt`/`nodes.csv` format, and the precise generating revision/configuration was not found in the archive. The most likely classes of explanation are a stale/incorrect metadata count or an archive-generation/labeling mismatch, but neither is proven.

Before using the count in an experiment report, retain both facts and treat the CSV's observed count (1,804) as the directly measured count. Do not silently edit metadata or “correct” the CSV. Resolve provenance if possible by locating the original archive generator or manifest; otherwise record the mismatch as a data-quality limitation and decide explicitly whether the CSV label column is the accepted target.

## Simulation time semantics

The archive's `time` field is an integer simulation step from 1 through 149. AMLSim itself runs a configured number of discrete simulation steps; its README's example config has `total_steps` and a `base_date` described as the date for step 0. Its log converter can map a day offset to a date by adding it to the configured base date. Those facts do not establish this archive's exact step interval or base date: the archive contains neither its generating config nor a timestamp column. Do not claim that one archive step is one calendar day or attach an actual date to these values without recovering that configuration.

For now, step order is suitable only as a relative temporal axis. AMLSim's public pattern parameters document periods in days, but the archive-specific mapping still needs verification.

## Leakage-safe temporal graph split proposal

A valid forward-looking node-classification split requires a verified *first positive pattern-entry/event step*. `fraudStep` is not currently trustworthy for that purpose, and `transactions.csv` has no transaction-level SAR label or alert/pattern ID. Do not train a temporal model until the event-time target can be reconstructed from authoritative AMLSim pattern-membership data or the archive generator.

If that target is verified, use a fixed 30-step forecast horizon over the observed 1–149 range:

| Partition | Feature graph snapshot includes edges through | Predict account pattern entry during |
| --- | ---: | ---: |
| Train | step 59 | steps 60–89 |
| Validation | step 89 | steps 90–119 |
| Test | step 119 | steps 120–149 |

At each cutoff, build a directed graph using only transactions with `time <= cutoff`. Compute node features only from account attributes and transaction history available by that cutoff. Define the target for an account as first entry into an authoritative positive cycle/fan-in pattern during the following 30 steps; label negatives only when their ground truth establishes no such entry in the horizon. Use accounts observable by the feature cutoff, or report a separate cold-start cohort if accounts first appear later. Do not include `fraudStep`, final-graph degrees/centrality, future neighbors, future transaction values, or held-out labels in features or message passing. Fit preprocessing and model parameters on the training period only; tune on validation and report test once. Report account-level class counts and PR-AUC, precision, recall, F1, confusion matrix, and false-positive rate.

The step cutoffs above are a proposed starting plan, not validated boundaries. Confirm step meaning, class support in each horizon, account observability, and pattern-entry labels first. If event/onset ground truth cannot be recovered, do not present the static final `isFraud` labels as a point-in-time temporal target. A static transductive node-classification experiment could be separately documented, but would not answer the temporal detection question.

## Unresolved questions and recommendation

1. Which AMLSim revision and generation configuration produced these three archive files?
2. Is `isFraud` precisely pattern-member status, a broader suspicious-account label, or another archive-specific rule? Does it correspond exactly to SAR membership?
3. What does `fraudStep=-1` mean for the 906 positive accounts with that value? What event does a non-negative step record?
4. Why does metadata undercount `isFraud=1` by one when all IDs are distinct and all positives have transaction edges?
5. What calendar interval and base date, if any, map `time=1..149` to dates?
6. Can the archive's pattern memberships/ground-truth onset be recovered so 30-step future labels can be formed without inferring them from unlabeled edges?

Recommendation: keep `isFraud` as a provisional account target only, exclude `fraudStep` from every model input, preserve the metadata discrepancy, and block temporal model training until onset semantics and archive provenance are resolved. The current evidence supports AMLSim as synthetic pattern data, not evidence of real-world fraud.

## Evidence references

- Local archive: `data/raw/amlsim/sample/20K_fanin200cycle200.tgz` (`metadata.txt`, `nodes.csv`, `transactions.csv`); read directly without extraction.
- Official AMLSim [Alerts and SARs documentation](https://github.com/IBM-Labs/AMLSim/wiki/Alerts-and-SARs).
- Official AMLSim [README and simulation configuration description](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/README.md).
- Current source: [`AMLSim.java`](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/src/main/java/amlsim/AMLSim.java), [`Account.java`](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/src/main/java/amlsim/Account.java), and [`convert_logs.py`](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/scripts/convert_logs.py).
- Obsolete upstream implementation with legacy `isFraud` naming: [`transaction_generator.py`](https://github.com/IBM-Labs/AMLSim/blob/7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca/scripts/obsolete/transaction_generator.py).
