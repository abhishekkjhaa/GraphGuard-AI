# AMLSim prepared graph data quality report

Prepared from the original archive on 2026-12-23. The archive was read and copied; the original compressed file was not modified. No model was trained.

## Source and outputs

- Source: `data/raw/amlsim/sample/20K_fanin200cycle200.tgz`
- Source SHA-256: `f187bc5784223cdee137ac603164f7183fd58f114090f39e2a12543b6bf48319`
- Project-owned extracted copy: `data/processed/amlsim/20K_fanin200cycle200/`
- Graph: `data/processed/amlsim/20K_fanin200cycle200/graph.graphml` (NetworkX `MultiDiGraph`)
- Node feature table: `node_features.csv`; target table: `node_labels.csv`
- Provisional labels: `isFraud`; the target is separate from features.
- Pattern metadata: `200 cycles and 200 fan-in`

Extracted member hashes:

- `alert.png`: `b22ce8a1e4003e3e130a77848e6c4c42c198e875a22835e50841e780b9e17439`
- `cc.png`: `841b04d6eedc926c201f9288114689f7fc3867309eb38dbc7e7407007610e962`
- `count.png`: `788a1af1f44bf7a6b0e3e3b32dc05ffbceb2bbe4d9cf2abfe9162ac804216ebc`
- `deg.png`: `4615d1439d1aeac67c6ba4e07bce5d1bacf1b43fa54466b8ac05e9a7f2dc6225`
- `diameter.png`: `45902ef93856819376c379d7070a06807cb601e81ef7d27dbf63fae5d729a740`
- `metadata.txt`: `be8fcd91ac7ca6c1827600c646f849440a3412f286e5d66357ea0f2432fb5754`
- `nodes.csv`: `c43ac5dccc8bd18f2a67f13d7aaa2291664291410b911c00f8577a071d2a2113`
- `transactions.csv`: `5f650f8b4ce7cc328f1334c65e719496920c422191adbf9fe67f8ae7cfa99fd5`
- `wcc.png`: `8720e175ea377c67aa560cf66de4daad15c9e71b6e8fc7e341ebf570619f13d4`

## Validation results

| Check | Result |
| --- | ---: |
| Account rows / distinct node IDs | 20,000 / 20,000 |
| Duplicate node IDs | 0 |
| Transaction rows / graph edges | 120,558 / 120,558 |
| Exact duplicate transaction rows (`source,target,value,time`) | 1,684 |
| Repeated ordered account pairs | 905 pairs; 3,217 rows after first |
| Self-loop transaction rows | 15 |
| Missing endpoint rows / distinct missing endpoint IDs | 0 / 0 |
| Isolated accounts | 20 |
| Simulation step range | 1–149 |
| Transaction value range | 2.51–599.91 |
| `isFraud=0` account labels | 18,196 (90.980%) |
| `isFraud=1` account labels | 1,804 (9.020%) |

The output graph is directed and uses `sourceNodeId -> targetNodeId`. It preserves every transaction row as a keyed parallel edge, including repeated account pairs and self-loops. Edge attributes are numeric `value` and integer simulation-step `time`; `transaction_row` is a deterministic 1-based source-row locator, not an AMLSim transaction ID.

## Metadata discrepancy

`metadata.txt` declares 1,803 fraud nodes, while `nodes.csv` contains 1,804 unique `isFraud=1` rows. The observed difference is **+1**. No label was changed and the metadata was preserved. This discrepancy remains unresolved; the CSV count is reported as observed data, not silently reconciled to metadata.

## Feature and label boundary

- Node feature: `init_balance` only.
- Target: `isFraud`, stored in `node_labels.csv`, separate from the feature table and absent from the NetworkX graph node attributes.
- Edge attributes: `value`, `time`.
- `fraudStep` remains in the preserved extracted source `nodes.csv` only. The preprocessing code does not read it; it is absent from the graph, `node_features.csv`, and `feature_schema.json`.
- Account IDs are graph keys, not model features. No native transaction ID is present.

`isFraud` is a provisional synthetic account target. Its exact relationship to current AMLSim SAR membership is not proven. `time` is an integer simulation step, not a calendar timestamp. The archive's generation config and calendar mapping are unavailable.

## Leakage-safe dataset specification (not trained)

Use snapshots only after the event-time target is resolved. Proposed rolling 30-step forecast windows are:

| Partition | Feature graph edges through | Target window |
| --- | ---: | ---: |
| Train | 59 | 60–89 |
| Validation | 89 | 90–119 |
| Test | 119 | 120–149 |

At each cutoff, features must use only edges and account data available on or before the cutoff. Define positive targets from verified first entry into an AMLSim positive pattern in the next window; do not infer onset from an undocumented field. Exclude `fraudStep` completely from inputs. Hold out future edges and labels from message passing, and fit preprocessing/model choices on train then validation only. If pattern-onset labels and account availability at cutoffs cannot be established, this temporal split is not yet executable and no temporal model result should be reported.

## Reproduction

From the project root, with Python and NetworkX already available (this script installs nothing):

```powershell
python src/graph/prepare_amlsim.py
```

The script verifies the original archive SHA-256, refuses to overwrite an existing dataset output or report, safely copies archive members, reconstructs the graph, validates counts/duplicates/loops/endpoints/labels, and writes outputs atomically. It does not train a model.
