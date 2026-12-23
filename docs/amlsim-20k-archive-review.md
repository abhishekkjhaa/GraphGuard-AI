# AMLSim 20K sample archive review

Inspected on 2026-12-23 from the checked-in sample archives under `data/raw/amlsim/sample/`. Inspection read tar member streams and CSV rows directly; no archive was extracted, changed, or used for training. The upstream repository worktree remained clean.

## Official documentation context

The [official AMLSim example-data guide](https://github.com/IBM-Labs/AMLSim/wiki/Download-Example-Data-Set) describes AMLSim as synthetic data, gives public benchmark scales from 100 accounts/10,000 transactions upward, and documents a v2.1 bank-mixed example of 20,000 accounts and 885,744 transactions. It does not document these three bundled `20K_*.tgz` files by name; the details below come from each archive's own `metadata.txt` and CSV content. AMLSim cautions that generated data do not reflect real data.

## Contents and common schemas

Each archive contains a top-level folder with:

- `metadata.txt` with node, transaction, and pattern counts;
- `nodes.csv` with header `nodeid,isFraud,init_balance,fraudStep`;
- `transactions.csv` with header `sourceNodeId,targetNodeId,value,time`;
- six PNG summaries: `deg.png`, `alert.png`, `diameter.png`, `count.png`, `wcc.png`, and `cc.png`.

The CSV headers establish these schemas:

- **Account/node table:** unique integer-like `nodeid`; binary `isFraud`; numeric `init_balance`; integer-like `fraudStep`.
- **Directed transaction/edge table:** `sourceNodeId` and `targetNodeId` account endpoints, numeric `value`, and integer `time` step.

There is no transaction ID column. `time` is present but stores simulation steps (observed range 1–149), not a wall-clock timestamp. A calendar mapping would require a verified sample-specific base date/step definition. The transaction table has no laundering label. `isFraud` is an account/node label only. Do not silently expand it into a transaction label or assign a row-number transaction ID as if it came from AMLSim.

All archives have 20,000 unique node IDs. Account-level positive labels are imbalanced. The node `fraudStep` field should be treated as a possible label-derived/leakage feature until its meaning and prediction-time availability are proven; some `isFraud=1` nodes have `fraudStep=-1`, so it is not a reliable substitute label.

## Archive comparison

| Archive | Archive size | Metadata patterns | CSV transaction rows | `isFraud=1` rows | Label rate |
| --- | ---: | --- | ---: | ---: | ---: |
| `20K_cycle200.tgz` | 1,280,049 bytes | 200 cycles | 117,805 | 945 | 4.73% |
| `20K_fanin200.tgz` | 1,285,084 bytes | 200 fan-in | 118,250 | 954 | 4.77% |
| `20K_fanin200cycle200.tgz` | 1,299,948 bytes | 200 cycles and 200 fan-in | 120,558 | 1,804 | 9.02% |

SHA-256 digests:

- `20K_cycle200.tgz`: `da85ffd26f2c0a082f69b038a9bb5ebd2b6e9c0df15707381aeddcfcb572ae20`
- `20K_fanin200.tgz`: `e2479ab7a1ecfcd369a7738c855364825561bf9d888d2ad53174e0ed10fd1f1b`
- `20K_fanin200cycle200.tgz`: `f187bc5784223cdee137ac603164f7183fd58f114090f39e2a12543b6bf48319`

The combined archive's metadata says **1,803 fraud nodes**, while its `nodes.csv` contains **1,804 unique rows with `isFraud=1`**. This discrepancy must be resolved or documented before treating metadata as ground truth. The two single-typology archives' metadata counts match their CSV label counts. In all three archives, the CSV label column is the directly observed node-label source.

## Recommendation

Recommend `20K_fanin200cycle200.tgz` for GraphGuard AI's first account-level graph-learning experiment after the metadata discrepancy is investigated. It provides both cycle and fan-in structures, the largest positive account count, 20,000 nodes, and 120,558 directed edges while remaining close in size to the single-typology samples. Use `nodes.csv.isFraud` as the account-level target only after validating label semantics. Use `sourceNodeId`/`targetNodeId` as directed endpoints. Treat transaction `value` and `time` as edge attributes, subject to point-in-time availability. Exclude or separately investigate `fraudStep` to prevent leakage.

If the combined metadata mismatch cannot be resolved, use `20K_cycle200.tgz` as the cleaner first controlled experiment: it has a single documented typology and matching account-label metadata. The fan-in sample is an equivalent single-typology alternative.

Before training, define the task as account/node classification, create a time-step-based split, build each graph only from edges available by that cutoff, and exclude future transaction edges and unavailable labels. Compare NetworkX-derived baselines, GraphSAGE, and GAT on the same account split and graph information. Report class imbalance and PR-AUC, precision, recall, F1, confusion matrix, and false-positive rate. No training was run as part of this review.
