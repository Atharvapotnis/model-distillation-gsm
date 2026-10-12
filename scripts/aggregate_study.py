#!/usr/bin/env python3
"""Aggregate completion and 95% parameter inclusion for a repeated study."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from model_distillation_gsm.workflows import DEFAULT_HOLD_TIMES, maxwell_fingerprint


PARAMETERS = ("G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso", "H_kin", "eta_p")
TRUTH_PARAMETERS = {
    "E": {"G"},
    "VE": {"G", "G_mw_0", "g_mw_0"},
    "EVP": {"G", "sigma_y", "H_kin", "eta_p"},
    "VEEP": {"G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso"},
    "VEVP": set(PARAMETERS),
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--lower", type=float, default=.025)
    parser.add_argument("--upper", type=float, default=.975)
    return parser.parse_args()


def _counter() -> dict[str, int]:
    return {"evaluated": 0, "covered": 0}


def _percentage(value: dict[str, int]) -> float | None:
    return 100.0 * value["covered"] / value["evaluated"] if value["evaluated"] else None


def _metric_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        key = f"{row['truth_class']}::{row['scope']}::{row['curve']}::{row['source']}::{row['metric']}"
        grouped.setdefault(key, []).append(float(row["value"]))
    return {
        key: {"mean": float(np.mean(values)), "std": float(np.std(values)), "trials": len(values)}
        for key, values in sorted(grouped.items())
    }


def _latest_samples(run: Path) -> tuple[Path, np.ndarray]:
    checkpoints = sorted((run / "03_distillation" / "checkpoints").glob("iteration_*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint under {run}")
    checkpoint = checkpoints[-1]
    with np.load(checkpoint / "parameter_samples.npz", allow_pickle=False) as payload:
        samples = np.asarray(payload["samples"], dtype=float)
    return checkpoint, samples


def main() -> None:
    args = _arguments()
    study = args.study_dir.resolve()
    package = Path(__file__).resolve().parents[1]
    design = json.loads((study / "study_design.json").read_text(encoding="utf-8"))
    output = study / "aggregate"
    output.mkdir(parents=True, exist_ok=True)
    overall = {name: _counter() for name in PARAMETERS}
    by_truth: dict[str, dict[str, dict[str, int]]] = {}
    rows: list[dict[str, object]] = []
    response_rows: list[dict[str, object]] = []
    maxwell_rows: list[dict[str, object]] = []

    for task in design["trials"]:
        truth_class = str(task["truth_class"])
        trial = str(task["trial_label"])
        base = study / "runs" / f"truth_{truth_class}" / trial
        result_file = base / "task_result.json"
        row: dict[str, object] = {
            "task_index": int(task["task_index"]),
            "truth_class": truth_class,
            "trial_index": int(task["trial_index"]),
            "final_candidate_class": str(task["final_candidate_class"]),
            "status": "incomplete",
            "checkpoint": "",
        }
        for name in PARAMETERS:
            row[f"covered_{name}"] = ""
        if not result_file.is_file():
            rows.append(row)
            continue
        result = json.loads(result_file.read_text(encoding="utf-8"))
        recorded_run = Path(str(result["final_run_dir"]))
        run = recorded_run if recorded_run.is_absolute() else package / recorded_run
        manifest_file = run / "run_manifest.json"
        if result.get("status") != "complete" or not manifest_file.is_file():
            rows.append(row)
            continue
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        checkpoint, samples = _latest_samples(run)
        names = tuple(manifest["candidate_parameter_names"])
        if samples.ndim != 2 or samples.shape[1] != len(names) or not np.isfinite(samples).all():
            raise ValueError(f"Invalid parameter sample matrix in {checkpoint}: {samples.shape}")
        truth = manifest["truth"]
        intervals = np.quantile(samples, [args.lower, args.upper], axis=0)
        row["status"] = "complete"
        row["checkpoint"] = checkpoint.name
        truth_counts = by_truth.setdefault(truth_class, {name: _counter() for name in PARAMETERS})
        for index, name in enumerate(names):
            # Inactive mechanisms have boundary values, not ordinary truth
            # marginals, and are deliberately excluded from raw coverage.
            if name not in TRUTH_PARAMETERS[truth_class]:
                continue
            covered = bool(intervals[0, index] <= float(truth[name]) <= intervals[1, index])
            row[f"covered_{name}"] = int(covered)
            overall[name]["evaluated"] += 1
            overall[name]["covered"] += int(covered)
            truth_counts[name]["evaluated"] += 1
            truth_counts[name]["covered"] += int(covered)
        metrics_file = run / "03_distillation" / "final_response_metrics.json"
        if not metrics_file.is_file():
            raise FileNotFoundError(f"Missing final response diagnostics: {metrics_file}")
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        for curve in metrics["curves"]:
            for source in ("gp", "nf"):
                for metric in ("coverage_95_percent", "rmse", "peak_absolute_truth", "nrmse_peak", "r2"):
                    if curve[source][metric] is None:
                        continue
                    response_rows.append({
                        "task_index": int(task["task_index"]),
                        "truth_class": truth_class,
                        "trial_index": int(task["trial_index"]),
                        "scope": "curve",
                        "curve": curve["curve"],
                        "source": source,
                        "metric": metric,
                        "value": curve[source][metric],
                        "points": curve[source]["points"],
                    })
        for scope in ("point_weighted", "equal_curve"):
            for source in ("gp", "nf"):
                for metric, value in metrics[scope][source].items():
                    if value is None or metric == "points":
                        continue
                    response_rows.append({
                        "task_index": int(task["task_index"]), "truth_class": truth_class,
                        "trial_index": int(task["trial_index"]), "scope": scope,
                        "curve": "ALL", "source": source, "metric": metric,
                        "value": value, "points": metrics[scope][source].get("points", ""),
                    })
        if {"G", "G_mw_0", "g_mw_0"}.issubset(names):
            fingerprint = maxwell_fingerprint(samples, names, truth, DEFAULT_HOLD_TIMES)
            for index, time in enumerate(fingerprint["hold_times_seconds"]):
                maxwell_rows.append({
                    "task_index": int(task["task_index"]), "truth_class": truth_class,
                    "trial_index": int(task["trial_index"]), "hold_time_seconds": time,
                    "truth": fingerprint["truth"][index], "median": fingerprint["median"][index],
                    "lower_95": fingerprint["lower_95"][index], "upper_95": fingerprint["upper_95"][index],
                    "covered_95": int(fingerprint["covered_95"][index]),
                })
        rows.append(row)

    fields = ["task_index", "truth_class", "trial_index", "final_candidate_class", "status", "checkpoint"] + [f"covered_{name}" for name in PARAMETERS]
    with (output / "trial_parameter_coverage.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    response_fields = ["task_index", "truth_class", "trial_index", "scope", "curve", "source", "metric", "value", "points"]
    with (output / "trial_curve_response_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=response_fields)
        writer.writeheader()
        writer.writerows(response_rows)
    maxwell_fields = ["task_index", "truth_class", "trial_index", "hold_time_seconds", "truth", "median", "lower_95", "upper_95", "covered_95"]
    with (output / "maxwell_fingerprint_coverage.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=maxwell_fields); writer.writeheader(); writer.writerows(maxwell_rows)

    complete = sum(row["status"] == "complete" for row in rows)
    summary = {
        "schema_version": 1,
        "study_name": design["study_name"],
        "credible_interval": [args.lower, args.upper],
        "tasks_expected": len(rows),
        "tasks_complete": complete,
        "coverage_scope": "parameters active in each generating truth class only",
        "parameters": {
            name: {**counts, "coverage_percent": _percentage(counts)}
            for name, counts in overall.items()
        },
        "by_truth_class": {
            truth: {
                name: {**counts, "coverage_percent": _percentage(counts)}
                for name, counts in values.items()
            }
            for truth, values in by_truth.items()
        },
        "response_metric_definition": {
            "aggregation": "mean and population standard deviation across completed seed trials",
            "coverage_95_percent": "complete measurement-grid truth inside pointwise 95% interval",
            "rmse": "root mean squared error in stress units",
            "peak_absolute_truth": "maximum absolute true stress on the evaluated coordinates",
            "nrmse_peak": "RMSE divided by maximum absolute true stress on the evaluated coordinates",
            "r2": "1-SSE/SST",
        },
        "response_metrics_by_truth_curve": _metric_summary(response_rows),
        "maxwell_fingerprint": {
            "definition": "R(t)=G+G_1 exp(-t/g_1)",
            "hold_times_seconds": list(DEFAULT_HOLD_TIMES),
            "rows": len(maxwell_rows),
            "coverage_by_time": {
                str(time): {
                    "covered": sum(int(row["covered_95"]) for row in maxwell_rows if row["hold_time_seconds"] == time),
                    "evaluated": sum(1 for row in maxwell_rows if row["hold_time_seconds"] == time),
                    "coverage_percent": (100.0*sum(int(row["covered_95"]) for row in maxwell_rows if row["hold_time_seconds"] == time)/sum(1 for row in maxwell_rows if row["hold_time_seconds"] == time)) if any(row["hold_time_seconds"] == time for row in maxwell_rows) else None,
                } for time in DEFAULT_HOLD_TIMES
            },
        },
    }
    (output / "study_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# {design['study_name']} aggregate",
        "",
        f"Completed tasks: **{complete}/{len(rows)}**",
        "",
        "| Parameter | Covered | Evaluated | Coverage |",
        "|---|---:|---:|---:|",
    ]
    for name, counts in overall.items():
        percentage = _percentage(counts)
        label = "—" if percentage is None else f"{percentage:.2f}%"
        lines.append(f"| `{name}` | {counts['covered']} | {counts['evaluated']} | {label} |")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[STUDY AGGREGATE] complete={complete}/{len(rows)} output={output}")


if __name__ == "__main__":
    main()
