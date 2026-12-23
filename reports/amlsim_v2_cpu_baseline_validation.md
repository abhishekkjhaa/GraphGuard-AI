# AMLSim v2 CPU baseline validation report

**Scope:** Logistic Regression and Random Forest, static transductive v2 primary features only. No GNN. The label CSV is scanned by ID, but test target values are not parsed or used; no test predictions or metrics were produced.

- Training rows: 12,000; validation rows: 4,000.
- Primary features: 19; experimental repetition features used: no.
- Split seed: 2027; assignment digest: `4f5a806f52535303ae6c6d381bb348953c39dc559cafc4a7ab4f194135a346f2`.
- Overall model selected by validation AP: `random_forest`.

## Validation metrics

| Model | Selected class weighting | Threshold (max validation F1) | AP / PR-AUC | ROC-AUC | Precision | Recall | F1 | TN | FP | FN | TP | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | `balanced` | 0.861717 | 0.7969 | 0.8970 | 0.9696 | 0.7064 | 0.8173 | 3631 | 8 | 106 | 255 | 0.0022 |
| random_forest | `None` | 0.286536 | 0.8122 | 0.9241 | 0.8793 | 0.7064 | 0.7834 | 3604 | 35 | 106 | 255 | 0.0096 |

Confusion matrices use `[[TN, FP], [FN, TP]]`. AP is the average-precision definition of PR-AUC. Thresholds were selected independently on validation by maximum F1; test target values did not enter selection.

## Class-imbalance handling

Both weighted and unweighted configurations were compared on validation. Logistic Regression’s `balanced` weights use inverse class frequency calculated from the training labels only; Random Forest’s `balanced_subsample` calculates class weights within training bootstrap samples. No validation or test rows were resampled.

| Model | Best unweighted validation AP | Best weighted validation AP | Weighted minus unweighted AP | Best unweighted ROC-AUC | Best weighted ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.7943 | 0.7969 | +0.0026 | 0.8890 | 0.8970 |
| random_forest | 0.8122 | 0.8076 | -0.0046 | 0.9241 | 0.9263 |

These are validation comparisons across each weighting mode’s best grid candidate. Weighting increased Logistic Regression AP slightly; for Random Forest, it decreased AP while slightly increasing ROC-AUC. These are observed results on the validation partition, not general claims about weighting. Full candidate results are saved in `model_selection_and_validation_metrics.json`.

## Data and limitations

The target remains provisional AMLSim `isFraud`. This is a synthetic terminal-graph benchmark only, not evidence of real-world AML detection. Validation metrics are for model/configuration and threshold selection; they are not final test estimates. The original test holdout remains unopened. The source label file remains readable locally, so future code must follow the documented boundary.
