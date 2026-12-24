"""Run three isolated AMLSim v2 90-epoch MLP seed repetitions and aggregate validation metrics."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Sequence

from src.graph.run_amlsim_mlp_convergence_90 import (
    DEFAULT_DATA_ROOT,
    REFERENCE_MLP_METRICS,
    TARGETS,
    run_mlp_convergence_90,
)

ADDITIONAL_SEEDS = (42, 123, 2026)
REFERENCE_SEED = 2027
# Frozen from the independently audited 90-epoch seed-2027 artifact. The
# single-run module's REFERENCE_MLP_METRICS intentionally remains the 60-epoch
# comparator used by its predeclared target calculation.
REFERENCE_90_SEED_METRICS = {
    "pr_auc_average_precision": 0.7261418027091231,
    "roc_auc": 0.9004437157022378,
    "f1": 0.7228525121555915,
    "selected_epoch": 90,
    "threshold": 0.7103161215782166,
}
EXPERIMENT_NAME = "amlsim_v2_self_only_mlp_multiseed_robustness_90"
DEFAULT_OUTPUT_ROOT = Path("/kaggle/working/graphguard_amlsim_v2_mlp_multiseed_robustness_seed2027")
METRICS = ("pr_auc_average_precision", "roc_auc", "f1")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _seed_row(seed: int, metrics: dict[str, Any], epoch: int, threshold: float) -> dict[str, Any]:
    roc_deterioration = REFERENCE_MLP_METRICS["roc_auc"] - float(metrics["roc_auc"])
    return {
        "seed": seed,
        "selected_checkpoint_epoch": epoch,
        "threshold": threshold,
        "pr_auc_average_precision": float(metrics["pr_auc_average_precision"]),
        "roc_auc": float(metrics["roc_auc"]),
        "f1": float(metrics["f1"]),
        "targets_met": {
            "validation_pr_auc": float(metrics["pr_auc_average_precision"]) >= TARGETS["minimum_validation_pr_auc"],
            "roc_auc_deterioration": roc_deterioration <= TARGETS["maximum_absolute_validation_roc_auc_deterioration"],
            "validation_f1": float(metrics["f1"]) >= TARGETS["minimum_validation_f1"],
        },
    }


def aggregate_seed_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute descriptive sample statistics from selected-checkpoint metrics."""
    by_seed = {int(row["seed"]): row for row in rows}
    expected_seeds = {*ADDITIONAL_SEEDS, REFERENCE_SEED}
    if len(by_seed) != len(rows) or set(by_seed) != expected_seeds:
        raise ValueError("Aggregation requires exactly one row for seeds 42, 123, 2026, and 2027")
    for seed, row in by_seed.items():
        for metric in METRICS:
            try:
                value = float(row[metric])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Seed {seed} has no valid selected-checkpoint {metric}") from exc
            if not math.isfinite(value):
                raise ValueError(f"Seed {seed} has non-finite selected-checkpoint {metric}")
    groups = {"additional_seeds": ADDITIONAL_SEEDS, "all_seeds_including_reference": (*ADDITIONAL_SEEDS, REFERENCE_SEED)}
    aggregate: dict[str, Any] = {}
    for group_name, seeds in groups.items():
        aggregate[group_name] = {}
        for metric in METRICS:
            values = [float(by_seed[seed][metric]) for seed in seeds]
            aggregate[group_name][metric] = {
                "mean": mean(values),
                "sample_standard_deviation": stdev(values),
                "minimum": min(values),
                "maximum": max(values),
                "n": len(values),
                "ddof": 1,
            }
    return aggregate


def run_multiseed_robustness(*, data_root: Path = DEFAULT_DATA_ROOT, output_root: Path = DEFAULT_OUTPUT_ROOT, device_name: str = "cuda") -> dict[str, Any]:
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite multi-seed output: {output_root}")
    run_dirs = {seed: output_root / f"convergence_90_seed{seed}" for seed in ADDITIONAL_SEEDS}
    existing = [str(path) for path in run_dirs.values() if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite seed output(s): " + ", ".join(existing))
    # Each per-seed runner repeats the full hash/schema preflight before training.
    output_root.mkdir(parents=True, exist_ok=False)
    seed_rows = []
    for seed in ADDITIONAL_SEEDS:
        result = run_mlp_convergence_90(data_root=data_root, output_dir=run_dirs[seed], device_name=device_name, seed=seed)
        summary = result["summary"]
        seed_rows.append(_seed_row(seed, summary["selected_validation_metrics"], summary["selected_checkpoint_epoch"], summary["selected_validation_metrics"]["threshold"]))
    reference_row = _seed_row(
        REFERENCE_SEED,
        REFERENCE_90_SEED_METRICS,
        int(REFERENCE_90_SEED_METRICS["selected_epoch"]),
        float(REFERENCE_90_SEED_METRICS["threshold"]),
    )
    aggregate = aggregate_seed_rows([*seed_rows, reference_row])
    summary = {
        "experiment": EXPERIMENT_NAME,
        "additional_seeds": list(ADDITIONAL_SEEDS),
        "reference_seed": REFERENCE_SEED,
        "seed_results": [*seed_rows, reference_row],
        "aggregate_statistics": aggregate,
        "statistic_definition": "sample standard deviation with ddof=1; descriptive validation variability only",
        "test_split_membership_accessed": False,
        "test_labels_parsed": False,
    }
    _atomic_json(output_root / "multiseed_summary.json", summary)
    csv_path = output_root / "multiseed_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        fields = ["seed", "selected_checkpoint_epoch", "threshold", *METRICS]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in summary["seed_results"]:
            writer.writerow({key: row[key] for key in fields})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(run_multiseed_robustness(data_root=args.data_root, output_root=args.output_root, device_name=args.device), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
