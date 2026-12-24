# Kaggle setup for the first GraphSAGE experiment

**Status:** setup instructions and preflight only. No AMLSim GraphSAGE training was started.
**Training platform:** free Kaggle Notebooks GPU runtime. No paid compute or subscriptions are used.

## 1. What is ready

The directed two-layer GraphSAGE implementation is in `src/graph/models/graphsage.py` and `src/graph/train_amlsim_graphsage.py`. It consumes the AMLSim v2 19-feature schema and exact v2 stratified train/validation assignments. It uses the entire directed transaction graph and all node feature rows as unlabeled transductive context. Its target reader receives only a file containing train and validation labels; test IDs and test labels are absent from the Kaggle bundle.

The bundle builder creates `data/processed/amlsim/kaggle_graphsage_v2_bundle/` from the existing v2 artifacts and prepared transaction CSV. It refuses to overwrite an existing bundle. It does not modify benchmark v1/v2 files or CPU baseline outputs.

## 2. Build and inspect the safe upload bundle locally

From the GraphGuard project root, with the project and GNN dependencies installed:

```powershell
python -m src.graph.prepare_amlsim_graphsage_kaggle_bundle
Get-ChildItem data/processed/amlsim/kaggle_graphsage_v2_bundle
python -m src.graph.kaggle_graphsage_preflight --allow-cpu --data-root data/processed/amlsim/kaggle_graphsage_v2_bundle
```

The builder exports these data files:

- `primary_account_features_v2.csv` — all 19 primary features for all nodes; unlabeled validation/test-node features are needed for the transductive graph.
- `feature_schema_v2.json` — feature definitions and excluded fields.
- `transactions.csv` — complete prepared directed transaction rows, including repeated edges.
- `split_manifest_kaggle.json` — exact v2 train/validation memberships and assignment digest only. Test membership and split class counts are omitted.
- `train_validation_labels.csv` — only `nodeid,isFraud` rows for train and validation IDs.
- `bundle_manifest.json` and `README.md` — bundle identity, hashes, scope, and boundary notes.

It does **not** copy `node_labels.csv`, the full original split manifest, `fraudStep`, experimental repetition features, the AMLSim archive/source checkout, GraphML, SynthAML data, or model artifacts. The packager scans the original label CSV by account ID locally, parses target values only for train/validation IDs, then writes a new two-column target file. The test target text is not split or converted. This is an application-level boundary during local packaging; the source file remains locally readable.

## 3. Upload to Kaggle privately

Create a Kaggle Dataset from the **contents** of `kaggle_graphsage_v2_bundle/`, not from the project root. Keep its visibility **Private** and attach it only to the intended GraphGuard notebook/account. Kaggle documents that private datasets are visible to the owner and collaborators and that private is the default; do not select Public. See [Kaggle dataset visibility and creation](https://www.kaggle.com/docs/datasets).

Before upload, inspect the bundle directory and confirm it contains only the files listed above. Never add the original `node_labels.csv`, `nodes.csv`, original full split manifest, archives, raw AMLSim checkout, SynthAML file, `.git`, `.env`, Kaggle API token, model files, or local checkpoints. Uploading this synthetic sample does not make it real banking data; continue to describe it as synthetic AMLSim data and follow the source dataset's terms.

The exact expected Kaggle mount is `/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe`. The preflight defaults to this path and also accepts `--data-root` or `GRAPHGUARD_AMLSIM_V2_DIR` overrides. Write logs and checkpoints to `/kaggle/working/`, never back into the read-only input.

## 4. Install PyG without replacing Kaggle's PyTorch

The local CPU-tested pair is `torch==2.10.0` and `torch-geometric==2.8.0` (Python 3.11.4; CPU wheel). `requirements-gnn.txt` records that pair for local reproduction. PyG's installation documentation lists PyTorch 2.10 and Python 3.10–3.14 as supported and says the core package requires PyTorch but not optional compiled extension packages for basic use. The model uses only `SAGEConv`, so it does not need `pyg-lib`, `torch-scatter`, or `torch-sparse`. See the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html).

In Kaggle, first select a GPU accelerator in Notebook settings and restart the session. Check the runtime's existing CUDA PyTorch build **before** installing PyG. Then install the Kaggle-specific dependency file with `--no-deps`; that file deliberately contains no `torch` requirement, so pip cannot replace Kaggle's CUDA-enabled PyTorch:

```python
import torch
print("torch:", torch.__version__)
print("torch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
```

```python
%pip install --no-deps -r /kaggle/working/GraphGuard-AI/requirements-kaggle-gnn.txt
```

The dependency file pins `torch-geometric==2.8.0` and lists the Python-level runtime dependencies used by the pipeline. If a required package is absent, `--no-deps` will not fetch undeclared transitive packages; use the listed file entries to install the missing dependency while leaving `torch` untouched. The preflight runs an actual `SAGEConv` operation on the selected device and fails if the installed pair is incompatible.

Kaggle notebook images and preinstalled package versions can change, and a GPU session may be queued or unavailable. Check the live runtime rather than assuming a specific GPU name or quota; Kaggle documents its notebook runtime and accelerator behavior in its [Notebook guide](https://www.kaggle.com/docs/notebooks) and [efficient GPU usage guide](https://www.kaggle.com/docs/efficient-gpu-usage). The pipeline uses one visible GPU, even if the runtime exposes more.

## 5. Run the notebook preflight

Make the current GraphGuard code available under `/kaggle/working/GraphGuard-AI`. The GraphSAGE files must be present there before running commands. If they have not yet been pushed to the GitHub `main` branch, do not clone that remote expecting these new files; upload the code files to the notebook or wait until the code is published.

Then run:

```python
DATA_ROOT = "/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe"
PROJECT_ROOT = "/kaggle/working/GraphGuard-AI"
```

```python
!python -m src.graph.kaggle_graphsage_preflight --data-root "{DATA_ROOT}"
```

The preflight checks Python version; PyTorch and PyG versions; CUDA availability; every visible GPU's name and total memory; a real `SAGEConv` forward pass on `cuda:0`; availability and hashes of the seven uploaded files; 19-feature schema and finite values; exact train/validation split membership; exact train/validation label membership; and every graph edge endpoint/value/time field. It checks for missing endpoints, counts repeated ordered pairs without removing them, and confirms the edge-row count against the bundle manifest. It also rejects an uploaded original `node_labels.csv`. It exits with an error if CUDA or the data contract is not ready. For local CPU validation only, `--allow-cpu` permits a CPU operator smoke test.

## 6. Exact first training command (do not run during setup)

After preflight passes and the experiment is intentionally started, set the mounted data path and a fresh output path:

```python
DATA_ROOT = "/kaggle/input/datasets/abhishekk019/graphguard-amlsim-v2-safe"
OUTPUT_DIR = "/kaggle/working/graphguard_amlsim_v2_graphsage_balanced_seed2027"
```

```python
!python -m src.graph.train_amlsim_graphsage \
  --manifest "{DATA_ROOT}/split_manifest_kaggle.json" \
  --schema "{DATA_ROOT}/feature_schema_v2.json" \
  --features "{DATA_ROOT}/primary_account_features_v2.csv" \
  --transactions "{DATA_ROOT}/transactions.csv" \
  --labels "{DATA_ROOT}/train_validation_labels.csv" \
  --output-dir "{OUTPUT_DIR}" \
  --device cuda \
  --class-weight balanced \
  --seed 2027 \
  --hidden-channels 64 \
  --dropout 0.3 \
  --learning-rate 0.001 \
  --weight-decay 0.0001 \
  --epochs 200 \
  --patience 20
```

This is a planned command, not a command run as part of setup. The training loader's defaults also point to the safe train/validation-only bundle, not the original all-labels CSV. It cannot calculate test metrics because test labels, test IDs, and test label counts are absent from its inputs. It may use all unlabeled node features and transaction edges under the declared transductive protocol.

For a later unweighted sensitivity run, use a distinct output directory and change only `--class-weight none`. Compare the resulting validation metrics; do not use the primary test labels for model, epoch, or threshold selection.

## 7. Checkpoints and interruption recovery

The script writes an atomic best checkpoint and an atomic latest checkpoint each epoch, plus a flushed JSONL log. Keep the full output directory. To resume in the same available output directory, rerun the identical command with `--resume`. If a Kaggle session is about to end, first save/download the output directory or preserve it as a notebook output, then restore it under the same path in a later session before resuming. The input Kaggle Dataset is read-only and is not used for checkpoints.

## 8. Checks run for setup

The project CPU environment used PyTorch `2.10.0+cpu` and PyG `2.8.0`. The full project AMLSim suite passed **37 tests**, including CPU forward/backward smoke, duplicate preservation, direction, masking, reproducibility, checkpoint/resume on a tiny synthetic fixture, and test-label-free bundle/preflight validation. The real safe-bundle preflight checks 20,000 nodes, 19 primary features, 120,558 transaction rows, all graph endpoints, and the v2 train/validation IDs without running training. The full AMLSim GraphSAGE experiment has not been run, no GNN result is claimed, and existing benchmark/CPU baseline result files were not changed.
