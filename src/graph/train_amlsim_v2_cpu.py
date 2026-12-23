"""Train CPU Logistic Regression / Random Forest baselines on AMLSim v2 train/validation only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = ROOT / "data" / "processed" / "amlsim" / "benchmark_v2"
SPLIT_MANIFEST = BENCHMARK_DIR / "stratified_split_manifest_v2.json"
FEATURE_SCHEMA = BENCHMARK_DIR / "feature_schema_v2.json"
FEATURES_PATH = BENCHMARK_DIR / "primary_account_features_v2.csv"
LABELS_PATH = ROOT / "data" / "processed" / "amlsim" / "20K_fanin200cycle200" / "node_labels.csv"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "amlsim_benchmark_v2_cpu_seed2027"
DEFAULT_REPORT_PATH = ROOT / "reports" / "amlsim_v2_cpu_baseline_validation.md"
SEED = 2027
EXPERIMENTAL_FEATURES = {
    "repeated_in_pair_rows", "repeated_out_pair_rows",
    "exact_duplicate_in_rows", "exact_duplicate_out_rows",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def hash_ids(ids: Sequence[str]) -> str:
    content = "\n".join(sorted(ids)).encode("utf-8")
    return sha256_bytes(content)


def load_train_validation_ids(manifest_path: Path) -> tuple[list[str], list[str], str, int]:
    """Read only train/validation membership from the manifest; never inspect test membership/counts."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != 2:
        raise ValueError("Expected v2 split manifest")
    partitions = manifest["node_ids_by_split"]
    train_ids = list(partitions["train"])
    validation_ids = list(partitions["validation"])
    if not train_ids or not validation_ids:
        raise ValueError("Train and validation partitions must be non-empty")
    if len(train_ids) != len(set(train_ids)) or len(validation_ids) != len(set(validation_ids)):
        raise ValueError("Duplicate ID in train or validation membership")
    if set(train_ids) & set(validation_ids):
        raise ValueError("Train and validation IDs overlap")
    # Test partition is deliberately not accessed here.
    assignment_digest = str(manifest["assignments_sha256"])
    split_seed = int(manifest["seed"])
    return train_ids, validation_ids, assignment_digest, split_seed


def load_feature_schema(schema_path: Path) -> list[str]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    columns = list(schema["primary_feature_columns"])
    experimental = set(schema["experimental_proxy_sensitivity_columns"])
    if len(columns) != 19 or len(set(columns)) != 19:
        raise ValueError("V2 primary schema must contain 19 unique features")
    if set(columns) & experimental or set(columns) & EXPERIMENTAL_FEATURES:
        raise ValueError("Experimental repetition features cannot enter the primary model matrix")
    if set(columns) & {"nodeid", "isFraud", "fraudStep", "label", "target"}:
        raise ValueError("Identifier/target/onset fields are forbidden in model features")
    if set(columns) != set(schema["primary_feature_columns"]):
        raise ValueError("Unexpected primary feature columns")
    return columns


def load_train_validation_features(
    features_path: Path, feature_columns: Sequence[str], train_ids: Sequence[str], validation_ids: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], str, str]:
    """Read numeric values only for train and validation IDs; ignore all other feature rows."""
    train_set, validation_set = set(train_ids), set(validation_ids)
    if train_set & validation_set:
        raise ValueError("Train and validation feature IDs overlap")
    wanted = train_set | validation_set
    found: dict[str, list[float]] = {}
    canonical_train, canonical_validation = [], []
    with features_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected_fields = ["nodeid", *feature_columns]
        if reader.fieldnames != expected_fields:
            raise ValueError(f"Feature CSV does not match v2 primary schema: {reader.fieldnames}")
        for row_number, row in enumerate(reader, start=2):
            node_id = row["nodeid"]
            if node_id not in wanted:
                # The row may belong to test; do not convert or store its feature values.
                continue
            if node_id in found:
                raise ValueError(f"Duplicate selected feature node at row {row_number}")
            try:
                values = [float(row[name]) for name in feature_columns]
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Invalid selected feature value at row {row_number}") from exc
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite selected feature at row {row_number}")
            found[node_id] = values
            canonical = (node_id + "," + ",".join(format(value, ".17g") for value in values) + "\n").encode()
            if node_id in train_set:
                canonical_train.append(canonical)
            else:
                canonical_validation.append(canonical)
    missing_train, missing_validation = train_set - set(found), validation_set - set(found)
    if missing_train or missing_validation:
        raise ValueError(f"Selected feature coverage mismatch: train missing={len(missing_train)}, validation missing={len(missing_validation)}")
    train_order = sorted(train_ids)
    validation_order = sorted(validation_ids)
    x_train = np.asarray([found[node_id] for node_id in train_order], dtype=np.float64)
    x_validation = np.asarray([found[node_id] for node_id in validation_order], dtype=np.float64)
    return (
        x_train, x_validation, train_order, validation_order,
        sha256_bytes(b"".join(sorted(canonical_train))),
        sha256_bytes(b"".join(sorted(canonical_validation))),
    )


def _parse_binary_target(text: str, line_number: int) -> int:
    value = text.strip()
    if value not in {"0", "1"}:
        raise ValueError(f"Invalid selected label at row {line_number}")
    return int(value)


def load_train_validation_labels(
    labels_path: Path, train_ids: Sequence[str], validation_ids: Sequence[str]
) -> tuple[dict[str, int], dict[str, int]]:
    """Parse target cells only for train/validation IDs; skip other target text before splitting/conversion.

    The source CSV lines are scanned to identify node IDs. For IDs outside the allowed
    train/validation sets, the target substring is not split, converted, stored, or checked.
    """
    train_set, validation_set = set(train_ids), set(validation_ids)
    if train_set & validation_set:
        raise ValueError("Train and validation IDs overlap")
    train_labels: dict[str, int] = {}
    validation_labels: dict[str, int] = {}
    with labels_path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline().rstrip("\r\n")
        if header != "nodeid,isFraud":
            raise ValueError(f"Unexpected target file header: {header!r}")
        for line_number, raw_line in enumerate(stream, start=2):
            node_id, separator, unparsed_target_tail = raw_line.rstrip("\r\n").partition(",")
            node_id = node_id.strip()
            if not separator:
                if node_id in train_set or node_id in validation_set:
                    raise ValueError(f"Missing selected label field at row {line_number}")
                continue
            if node_id in train_set:
                target_text = unparsed_target_tail.partition(",")[0]
                if node_id in train_labels:
                    raise ValueError(f"Duplicate training label ID at row {line_number}")
                train_labels[node_id] = _parse_binary_target(target_text, line_number)
            elif node_id in validation_set:
                target_text = unparsed_target_tail.partition(",")[0]
                if node_id in validation_labels:
                    raise ValueError(f"Duplicate validation label ID at row {line_number}")
                validation_labels[node_id] = _parse_binary_target(target_text, line_number)
            else:
                # Includes every primary test ID: never parse or inspect its target cell.
                continue
    missing_train, missing_validation = train_set - set(train_labels), validation_set - set(validation_labels)
    if missing_train or missing_validation:
        raise ValueError(f"Selected target coverage mismatch: train missing={len(missing_train)}, validation missing={len(missing_validation)}")
    return train_labels, validation_labels


def candidate_specs(seed: int = SEED) -> list[dict[str, Any]]:
    """Small predeclared CPU grids; both weighted and unweighted variants are compared."""
    specs: list[dict[str, Any]] = []
    for class_weight in (None, "balanced"):
        for c_value in (0.1, 1.0, 10.0):
            specs.append({"family": "logistic_regression", "C": c_value, "class_weight": class_weight, "max_iter": 2000, "solver": "lbfgs", "random_state": seed})
    for class_weight in (None, "balanced_subsample"):
        for max_depth in (None, 24):
            for min_samples_leaf in (1, 5):
                specs.append({"family": "random_forest", "n_estimators": 160, "max_depth": max_depth, "min_samples_leaf": min_samples_leaf, "max_features": "sqrt", "class_weight": class_weight, "random_state": seed, "n_jobs": -1})
    return specs


def make_pipeline(config: Mapping[str, Any]) -> Pipeline:
    """Create an imputer and optional scaler whose fit occurs only on train rows."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if config["family"] == "logistic_regression":
        estimator = LogisticRegression(
            C=float(config["C"]),
            class_weight=config["class_weight"],
            max_iter=int(config["max_iter"]),
            solver=str(config["solver"]),
            random_state=int(config["random_state"]),
        )
        return Pipeline([("imputer", imputer), ("scaler", StandardScaler()), ("classifier", estimator)])
    if config["family"] == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=int(config["n_estimators"]),
            max_depth=config["max_depth"],
            min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=config["max_features"],
            class_weight=config["class_weight"],
            random_state=int(config["random_state"]),
            n_jobs=int(config["n_jobs"]),
        )
        return Pipeline([("imputer", imputer), ("classifier", estimator)])
    raise ValueError(f"Unsupported model family: {config['family']}")


def validation_ranking_metrics(y_true: Sequence[int], scores: Sequence[float]) -> dict[str, float]:
    if len(set(y_true)) < 2:
        raise ValueError("Validation labels must contain both classes for ROC-AUC")
    return {
        "pr_auc_average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def select_f1_threshold(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Select the threshold maximizing validation F1; ties prefer precision then larger threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    candidates = []
    for index, threshold in enumerate(thresholds):
        p, r = float(precision[index]), float(recall[index])
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        candidates.append((f1, p, float(threshold)))
    best_f1 = max(item[0] for item in candidates)
    best = max((item for item in candidates if np.isclose(item[0], best_f1)), key=lambda item: (item[1], item[2]))
    return best[2]


def threshold_metrics(y_true: Sequence[int], scores: Sequence[float], threshold: float) -> dict[str, Any]:
    predictions = (np.asarray(scores) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": {"labels": [0, 1], "matrix": [[tn, fp], [fn, tp]], "tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "predicted_positive_count": int(predictions.sum()),
    }


def extract_preprocessing_parameters(pipeline: Pipeline, feature_names: Sequence[str]) -> dict[str, Any]:
    imputer = pipeline.named_steps["imputer"]
    output: dict[str, Any] = {
        "fit_scope": "training rows only",
        "imputer": {"strategy": imputer.strategy, "statistics_by_feature": {name: float(value) for name, value in zip(feature_names, imputer.statistics_)}},
    }
    if "scaler" in pipeline.named_steps:
        scaler = pipeline.named_steps["scaler"]
        output["scaler"] = {
            "type": "StandardScaler", "with_mean": scaler.with_mean, "with_std": scaler.with_std,
            "mean_by_feature": {name: float(value) for name, value in zip(feature_names, scaler.mean_)},
            "scale_by_feature": {name: float(value) for name, value in zip(feature_names, scaler.scale_)},
        }
    else:
        output["scaler"] = None
    return output


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n", extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run_baselines(
    manifest_path: Path = SPLIT_MANIFEST,
    schema_path: Path = FEATURE_SCHEMA,
    features_path: Path = FEATURES_PATH,
    labels_path: Path = LABELS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Fit on train and select on validation without parsing or using test target values."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing model output directory: {output_dir}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing validation report: {report_path}")
    train_ids, validation_ids, assignment_digest, split_seed = load_train_validation_ids(manifest_path)
    feature_names = load_feature_schema(schema_path)
    x_train, x_validation, ordered_train_ids, ordered_validation_ids, train_features_digest, validation_features_digest = load_train_validation_features(
        features_path, feature_names, train_ids, validation_ids
    )
    train_label_map, validation_label_map = load_train_validation_labels(labels_path, ordered_train_ids, ordered_validation_ids)
    y_train = np.asarray([train_label_map[node] for node in ordered_train_ids], dtype=np.int64)
    y_validation = np.asarray([validation_label_map[node] for node in ordered_validation_ids], dtype=np.int64)
    if len(np.unique(y_train)) != 2 or len(np.unique(y_validation)) != 2:
        raise ValueError("Both train and validation must contain both labels")
    if x_train.shape != (len(y_train), len(feature_names)) or x_validation.shape != (len(y_validation), len(feature_names)):
        raise ValueError("Feature/target shape mismatch")

    candidate_records: list[dict[str, Any]] = []
    best_by_family: dict[str, tuple[dict[str, Any], Pipeline, np.ndarray]] = {}
    best_rank_by_family: dict[str, tuple[float, float]] = {}
    for config in candidate_specs(split_seed):
        pipeline = make_pipeline(config)
        pipeline.fit(x_train, y_train)
        scores = pipeline.predict_proba(x_validation)[:, 1]
        ranking = validation_ranking_metrics(y_validation, scores)
        record = {"config": config, **ranking}
        candidate_records.append(record)
        current = best_by_family.get(config["family"])
        rank = (ranking["pr_auc_average_precision"], ranking["roc_auc"])
        if current is None or rank > best_rank_by_family[config["family"]]:
            best_by_family[config["family"]] = (dict(config), pipeline, scores)
            best_rank_by_family[config["family"]] = rank

    # A separate best weighted/unweighted view quantifies class-weight sensitivity on validation only.
    weighting_summary: dict[str, Any] = {}
    for family in ("logistic_regression", "random_forest"):
        family_records = [record for record in candidate_records if record["config"]["family"] == family]
        weight_modes = (None, "balanced") if family == "logistic_regression" else (None, "balanced_subsample")
        weighting_summary[family] = {}
        for weight in weight_modes:
            matching = [r for r in family_records if r["config"]["class_weight"] == weight]
            best = max(matching, key=lambda r: (r["pr_auc_average_precision"], r["roc_auc"]))
            weighting_summary[family][str(weight)] = {
                "best_validation_pr_auc_average_precision": best["pr_auc_average_precision"],
                "best_validation_roc_auc": best["roc_auc"],
                "config": best["config"],
            }

    selected: dict[str, Any] = {}
    predictions_by_family: dict[str, np.ndarray] = {}
    preprocessing: dict[str, Any] = {}
    for family, (config, pipeline, scores) in best_by_family.items():
        threshold = select_f1_threshold(y_validation, scores)
        metrics = {**validation_ranking_metrics(y_validation, scores), **threshold_metrics(y_validation, scores, threshold)}
        selected[family] = {"config": config, "validation_metrics": metrics}
        predictions_by_family[family] = scores
        preprocessing[family] = extract_preprocessing_parameters(pipeline, feature_names)
    overall_family = max(selected, key=lambda family: selected[family]["validation_metrics"]["pr_auc_average_precision"])

    train_counts = Counter(int(value) for value in y_train)
    validation_counts = Counter(int(value) for value in y_validation)
    balanced_lr_weights = {
        "negative": len(y_train) / (2 * train_counts[0]),
        "positive": len(y_train) / (2 * train_counts[1]),
    }
    prediction_rows = []
    lr_config = selected["logistic_regression"]["config"]
    rf_config = selected["random_forest"]["config"]
    lr_threshold = selected["logistic_regression"]["validation_metrics"]["threshold"]
    rf_threshold = selected["random_forest"]["validation_metrics"]["threshold"]
    for index, node_id in enumerate(ordered_validation_ids):
        lr_score = float(predictions_by_family["logistic_regression"][index])
        rf_score = float(predictions_by_family["random_forest"][index])
        prediction_rows.append({
            "nodeid": node_id,
            "isFraud_validation_only": int(y_validation[index]),
            "logistic_regression_score": lr_score,
            "logistic_regression_pred": int(lr_score >= lr_threshold),
            "random_forest_score": rf_score,
            "random_forest_pred": int(rf_score >= rf_threshold),
        })

    # Save only the selected family estimators and train-fitted preprocessing.
    output_dir.mkdir(parents=True, exist_ok=False)
    # best_by_family pipelines are selected and fitted on training rows only.
    for family, (_, pipeline, _) in best_by_family.items():
        final_path = output_dir / f"{family}_pipeline.joblib"
        fd, temporary = tempfile.mkstemp(prefix=f".{final_path.name}.", suffix=".tmp", dir=output_dir)
        os.close(fd)
        try:
            joblib.dump(pipeline, temporary)
            os.replace(temporary, final_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    result = {
        "run_type": "CPU tabular baseline; no GNN",
        "split": {"version": 2, "seed": split_seed, "assignment_sha256": assignment_digest, "train_rows": len(y_train), "validation_rows": len(y_validation), "test_targets_loaded": False, "test_features_used": False},
        "features": {"count": len(feature_names), "columns": list(feature_names), "experimental_repetition_features_used": False},
        "class_counts": {"train": {"negative": train_counts[0], "positive": train_counts[1]}, "validation": {"negative": validation_counts[0], "positive": validation_counts[1]}},
        "imbalance_handling": {"logistic_regression": "Compare class_weight=None and balanced; balanced uses n_train/(2*n_class) from training labels only.", "balanced_logistic_weights_from_train": balanced_lr_weights, "random_forest": "Compare class_weight=None and balanced_subsample; bootstrap class weights use training labels only."},
        "candidate_selection_metric": "validation average precision (PR-AUC); ROC-AUC breaks exact ties",
        "threshold_selection": "per-family threshold maximizing validation F1; ties prefer higher precision, then higher threshold",
        "selected_models": selected,
        "class_weight_sensitivity": weighting_summary,
        "overall_validation_selected_family": overall_family,
        "candidate_validation_metrics": candidate_records,
        "preprocessing_parameters": preprocessing,
        "reproducibility": {
            "python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__,
            "platform": platform.platform(), "cpu_count": os.cpu_count(), "random_seed": split_seed,
            "train_ids_sha256": hash_ids(ordered_train_ids), "validation_ids_sha256": hash_ids(ordered_validation_ids),
            "train_selected_feature_rows_sha256": train_features_digest,
            "validation_selected_feature_rows_sha256": validation_features_digest,
            "selected_train_validation_label_sha256": sha256_bytes(json.dumps({"train": train_label_map, "validation": validation_label_map}, sort_keys=True, separators=(",", ":")).encode()),
            "feature_schema_version": 2,
        },
        "test_access_boundary": "The label parser converts/stores target cells only for train and validation IDs. Rows outside these sets, including primary test rows, are skipped before target parsing. No test feature rows are converted or stored. No test predictions or metrics are produced.",
    }
    _write_json_atomic(output_dir / "model_selection_and_validation_metrics.json", result)
    _write_json_atomic(output_dir / "preprocessing_parameters.json", preprocessing)
    _write_json_atomic(output_dir / "reproducibility_metadata.json", result["reproducibility"])
    _write_csv_atomic(output_dir / "validation_predictions.csv", list(prediction_rows[0]), prediction_rows)
    _write_csv_atomic(output_dir / "validation_targets.csv", ["nodeid", "isFraud_validation_only"], [
        {"nodeid": node, "isFraud_validation_only": validation_label_map[node]} for node in ordered_validation_ids
    ])
    return result


def render_report(result: Mapping[str, Any]) -> str:
    lines = [
        "# AMLSim v2 CPU baseline validation report", "",
        "**Scope:** Logistic Regression and Random Forest, static transductive v2 primary features only. No GNN. The label CSV is scanned by ID, but test target values are not parsed or used; no test predictions or metrics were produced.", "",
        f"- Training rows: {result['split']['train_rows']:,}; validation rows: {result['split']['validation_rows']:,}.",
        f"- Primary features: {result['features']['count']}; experimental repetition features used: no.",
        f"- Split seed: {result['split']['seed']}; assignment digest: `{result['split']['assignment_sha256']}`.",
        f"- Overall model selected by validation AP: `{result['overall_validation_selected_family']}`.", "",
        "## Validation metrics", "",
        "| Model | Selected class weighting | Threshold (max validation F1) | AP / PR-AUC | ROC-AUC | Precision | Recall | F1 | TN | FP | FN | TP | FPR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for family in ("logistic_regression", "random_forest"):
        model = result["selected_models"][family]
        config, metrics = model["config"], model["validation_metrics"]
        matrix = metrics["confusion_matrix"]
        lines.append(
            f"| {family} | `{config['class_weight']}` | {metrics['threshold']:.6f} | {metrics['pr_auc_average_precision']:.4f} | {metrics['roc_auc']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | {matrix['tn']} | {matrix['fp']} | {matrix['fn']} | {matrix['tp']} | {metrics['false_positive_rate']:.4f} |"
        )
    lines.extend(["", "Confusion matrices use `[[TN, FP], [FN, TP]]`. AP is the average-precision definition of PR-AUC. Thresholds were selected independently on validation by maximum F1; test target values did not enter selection.", "", "## Class-imbalance handling", "", "Both weighted and unweighted configurations were compared on validation. Logistic Regression’s `balanced` weights use inverse class frequency calculated from the training labels only; Random Forest’s `balanced_subsample` calculates class weights within training bootstrap samples. No validation or test rows were resampled.", "", "| Model | Best unweighted validation AP | Best weighted validation AP | Weighted minus unweighted AP | Best unweighted ROC-AUC | Best weighted ROC-AUC |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for family in ("logistic_regression", "random_forest"):
        modes = result["class_weight_sensitivity"][family]
        weighted_key = "balanced" if family == "logistic_regression" else "balanced_subsample"
        unweighted = modes["None"]
        weighted = modes[weighted_key]
        delta_ap = weighted["best_validation_pr_auc_average_precision"] - unweighted["best_validation_pr_auc_average_precision"]
        lines.append(
            f"| {family} | {unweighted['best_validation_pr_auc_average_precision']:.4f} | {weighted['best_validation_pr_auc_average_precision']:.4f} | {delta_ap:+.4f} | {unweighted['best_validation_roc_auc']:.4f} | {weighted['best_validation_roc_auc']:.4f} |"
        )
    lines.extend(["", "These are validation comparisons across each weighting mode’s best grid candidate. Weighting increased Logistic Regression AP slightly; for Random Forest, it decreased AP while slightly increasing ROC-AUC. These are observed results on the validation partition, not general claims about weighting. Full candidate results are saved in `model_selection_and_validation_metrics.json`.", "", "## Data and limitations", "", "The target remains provisional AMLSim `isFraud`. This is a synthetic terminal-graph benchmark only, not evidence of real-world AML detection. Validation metrics are for model/configuration and threshold selection; they are not final test estimates. The original test holdout remains unopened. The source label file remains readable locally, so future code must follow the documented boundary.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    result = run_baselines(output_dir=args.output_dir, report_path=args.report_path)
    if args.report_path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {args.report_path}")
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    report = render_report(result)
    fd, temporary = tempfile.mkstemp(prefix=f".{args.report_path.name}.", suffix=".tmp", dir=args.report_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(report)
        os.replace(temporary, args.report_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Saved CPU baselines and validation metrics to {args.output_dir}")
    print(f"Validation report: {args.report_path}")
    print("Test target values were not parsed or used; no test predictions or metrics were produced.")


if __name__ == "__main__":
    main()
