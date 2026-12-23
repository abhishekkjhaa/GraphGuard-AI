# AMLSim benchmark v2 pre-training audit

**Status:** no model trained. The primary v2 test labels were not inspected after split generation.
**Scope:** v2 protocol, generated v2 features/manifests, source code, v2 synthetic-fixture tests and ID/edge-only validation.

## Result

V2 separates the primary 19-feature set from four audit-flagged repetition features. New seed-2027 manifests were generated; the primary split has 12,000/4,000/4,000 node IDs and is stratified by class as verified within split generation. After the primary manifest was written, no raw target file or primary test-label value was read. The v1 artifacts remain unchanged.

## V1 preservation

Read-only SHA-256 verification after v2 creation matched the hashes recorded before this work:

| benchmark_v1 artifact | SHA-256 |
| --- | --- |
| `account_features_v1.csv` | `cded79869a29c4a8a37f2403c4755c563a8ad7953f7bd75980840481bbde38a9` |
| `community_split_manifest_v1.json` | `8e2c1f704527fc8aab568e7f544e4c2f5f266a33881a7c2e5b99a3f37b4aecc9` |
| `feature_schema_v1.json` | `f3f8d47a5e9651c40bb209adb90a75d0ad826792f1a2496cb4514f1ae4f62257` |
| `stratified_split_manifest_v1.json` | `9696d459bc878c924d37ebbefc625315c489abf2a34efa4acc55069b0151885c` |

All four matched exactly. No existing data, v1 manifest, report or artifact was rewritten.

## Feature boundary

- `primary_account_features_v2.csv`: 20,000 rows, 19 primary features plus `nodeid` join key.
- `experimental_repetition_features_v2.csv`: 20,000 rows, four separate repetition features plus `nodeid`.
- The two feature-name groups are disjoint and together cover the prior 23 features.
- `isFraud` and `fraudStep` are absent from both feature CSV schemas. The v2 builder does not open either `nodes.csv` or `node_labels.csv`.
- The four experimental features are explicitly marked as candidate simulator-label proxies in the v2 schema and do not enter the primary feature CSV.
- No scaling, imputation, clipping or learned preprocessing is performed. Future learned preprocessing is required to fit on train only.

Feature generation ran before split generation. The new feature schema explains each calculation and states that graph-derived features use the complete terminal graph and are permissible only for this static transductive benchmark. They are not suitable for point-in-time detection claims.

## Split and holdout checks

The primary manifest contains exactly 12,000 train IDs, 4,000 validation IDs and 4,000 test IDs. ID-only checks confirmed no repeated IDs, pairwise disjoint membership, complete coverage of the 20,000 safe node-feature IDs, and a matching assignment digest. Per-class quota validation ran inside the split generator before writing the manifest. The post-generation audit deliberately did not read the manifest’s test class-count field or `node_labels.csv`.

The v2 community manifest contains whole-community memberships and is explicitly marked `edge_disjoint: false`. The audit checked community membership against its partition IDs without reading target values. **48,168 transaction rows cross community split boundaries.** Therefore this is a community-grouped label holdout with shared graph context; it must not be called edge-disjoint. Any future community GNN evaluation needs a declared boundary-edge policy.

## Exact label-access boundary

- Before split generation, feature construction read only `node_features.csv` and `transactions.csv`; no target data was used for feature selection or preprocessing.
- The one-time v2 split generator read labels to create the stratified split, allocate whole communities after label-blind detection, and calculate aggregate class counts. These counts were written as split-generation metadata; no model decision was made from them.
- The primary v2 manifest is written last. Immediately afterward, the generator clears its in-memory label map and exits. A guard now refuses to rerun when the primary v2 manifest already exists, before opening the raw label file.
- After the primary manifest was written, verification used only node IDs from feature data, the manifest membership lists, feature schemas/CSVs and transaction endpoints. The post-split tests used synthetic label fixtures only. No model training or hyperparameter selection exists.
- The masking helper exposes labels only for train IDs and returns `None` for validation/test IDs. There is no trainer yet, so end-to-end caller isolation is not implemented. The original target CSV remains locally readable; this is a procedural code boundary, not an OS access-control guarantee. Future model selection may use validation labels only for validation scoring. The primary test labels must stay unopened until a separately declared final evaluation.

Because the v1 audit had already examined all v1 labels, v2 uses a newly seeded manifest. The v2 primary test labels remain untouched after generation; do not use them in feature decisions or model selection.

## Tests and checks

Command run before creating the production v2 split: `python -m unittest discover -s tests -p "test_amlsim_benchmark_v2.py" -v` — **8/8 passed**. After adding the pre-read sealed-manifest guard, reran the same command using only synthetic fixtures — **9/9 passed**.

The v2 tests cover primary/experimental feature separation, deterministic stratified assignments and exact per-class fixture quotas, split exclusivity/exhaustiveness, train-only target masking, label-blind community detection and whole-group assignment, explicit non-edge-disjoint status, manifest content without per-node labels, and refusal to access labels when a primary v2 manifest already exists.

Post-split production checks verified v2 row/column counts, feature group separation, exact ID coverage and assignment hash, whole-community membership, `edge_disjoint=false`, boundary crossing count, and all four v1 artifact hashes. No production test-label file or test-class-count field was accessed during these checks.

## Limitations / not complete

- `isFraud` remains provisional and archive semantics remain unresolved.
- Full terminal graph features can be simulator-pattern proxies even without direct target fields; the v2 primary removes the strongest repetition candidates but is not certified proxy-free.
- There is no training, scaling, imputation, tuning or evaluation implementation. Training-only preprocessing and the evaluation boundary are protocol requirements, not yet enforced by a trainer.
- The original `node_labels.csv` remains readable on disk; the v2 guard protects only split-command reruns, not arbitrary future scripts.
- The community split is not edge-disjoint; 48,168 cross-partition transaction rows remain in the full source graph.
- No real-world AML capability or cross-dataset generalization is established.
