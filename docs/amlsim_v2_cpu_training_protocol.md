# AMLSim v2 CPU baseline training protocol

**Status:** CPU baseline run prepared; exploratory validation results are written to `reports/amlsim_v2_cpu_baseline_validation.md`.
**Benchmark:** AMLSim v2 primary transductive node split, seed 2027.

## Scope and inputs

This pipeline runs two tabular baselines: Logistic Regression and Random Forest. It uses only the 19 columns enumerated as `primary_feature_columns` in `data/processed/amlsim/benchmark_v2/feature_schema_v2.json`. The four repetition and exact-duplicate features in the experimental artifact are never opened. `fraudStep`, identifiers as predictors, and target-derived values are excluded. No GNN is trained.

The immutable inputs are the v2 primary feature CSV, the v2 stratified split manifest, the v2 schema, and the existing `node_labels.csv`. Output files are placed in `models/amlsim_benchmark_v2_cpu_seed2027/`; the validation summary is written to `reports/amlsim_v2_cpu_baseline_validation.md`. Existing benchmark source files are read only.

## Access boundary

1. The manifest reader accesses only `node_ids_by_split.train`, `node_ids_by_split.validation`, the split seed, and assignment digest. It does not access test membership or aggregate test label counts.
2. The feature reader converts and stores feature values only for training and validation IDs. It skips other rows before converting feature cells.
3. The label reader scans raw CSV lines to identify account IDs, then parses target text only for training and validation IDs. For every other ID, including test IDs, it does not split, convert, retain, count, hash, or validate the target field. This is an application-level boundary: the file reader encounters each CSV line while scanning for IDs, but test target values do not enter the model data or selection logic.
4. Fits receive only training feature rows and training labels. Validation features and labels are used for candidate selection, threshold selection and validation reporting. No test features, labels, predictions or metrics are used.
5. The pipeline does not provide operating-system access control: the source label file remains readable in the project. This is an enforced code path and documented process boundary, not a claim that the underlying file bytes are inaccessible during the ID scan. A final test evaluation requires a later, separately declared step after model and protocol freeze.

## Preprocessing and candidate selection

Each pipeline uses a median `SimpleImputer` fit by `Pipeline.fit` on training rows only. Logistic Regression additionally uses a training-fitted `StandardScaler`; Random Forest receives imputed, unscaled values. There are no learned transforms fitted on validation data.

The small predeclared CPU grids are:

- Logistic Regression: `C` in 0.1, 1, 10; `class_weight` in unweighted or `balanced`; L-BFGS, maximum 2,000 iterations.
- Random Forest: 160 trees; `max_depth` in unlimited or 24; `min_samples_leaf` in 1 or 5; `max_features=sqrt`; `class_weight` in unweighted or `balanced_subsample`; fixed seed and all available CPU workers.

Within each family, average precision (reported as PR-AUC) ranks candidates on validation; ROC-AUC breaks exact PR-AUC ties. Each selected family gets an independent threshold maximizing validation F1; ties prefer higher precision and then a higher threshold. These choices are validation results and can be optimistic because the same validation set selects configurations and thresholds. No final test score is reported.

## Class imbalance

The pipeline compares weighted and unweighted candidates. Logistic Regression's balanced weights use `n_train / (2 * n_class)` computed from training labels. Random Forest's `balanced_subsample` calculates weights within bootstrap samples from training data. No resampling is done, so validation remains at its observed class distribution. Candidate-level validation metrics and the best weighted/unweighted results are saved to expose the observed sensitivity. Weighting is not assumed to improve performance; its impact must be read from the measured validation results.

## Artifacts and reproducibility

The run saves selected fitted pipelines, candidate configurations and validation ranking metrics, selected validation metrics and confusion matrices, validation scores/predictions/targets, training-fitted imputer/scaler parameters, and metadata with software versions, platform, CPU count, split seed, and hashes of train/validation IDs and selected train/validation inputs. No test-derived output is saved.

Run focused tests with:

```powershell
python -m unittest discover -s tests -p "test_amlsim_v2_cpu.py" -v
```

Run the baseline once with:

```powershell
python src/graph/train_amlsim_v2_cpu.py
```

The script refuses to overwrite an existing output directory or report. To create another run, first choose a new output path while retaining this run unchanged.

## Interpretation

`isFraud` remains a provisional AMLSim synthetic label with unresolved semantics documented elsewhere in the project. This static full-graph feature benchmark can study within-simulation interpolation only. Validation performance does not establish real-world AML detection capability, temporal generalization, cross-dataset generalization, or graph-model value.
