#!/usr/bin/env python3
"""Expand one paper study YAML file into immutable per-task JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from model_distillation_gsm.workflows import (
    SeedPolicy,
    build_fixed_truth_design,
    build_model_discovery_design,
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, help="Override the YAML worker count")
    return parser.parse_args()


def _seed_policy(config: dict[str, object]) -> SeedPolicy:
    values = dict(config.get("seed_policy", {}))
    allowed = {"root_base", "observation_base", "calibration_base", "calibration_stride", "gp_base", "nf_base"}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown seed-policy fields: {sorted(unknown)}")
    return SeedPolicy(**{name: int(value) for name, value in values.items()})


def _build(config: dict[str, object], workers: int) -> dict[str, object]:
    kind = str(config.get("study_kind", ""))
    common = {
        "study_name": str(config["name"]),
        "worker_count": workers,
        "seed_policy": _seed_policy(config),
    }
    if kind == "fixed_truth_repeated_seeds":
        return build_fixed_truth_design(
            **common,
            truth_class=str(config["truth_class"]),
            trial_count=int(config["trials"]),
            candidate_class=str(config.get("candidate_class", config["truth_class"])),
            run_sobol=bool(config.get("run_sobol", False)),
        )
    if kind == "model_discovery_full_sobol_reduced":
        return build_model_discovery_design(
            **common,
            truth_classes=tuple(config["truth_classes"]),
            trials_per_truth=int(config["trials_per_truth"]),
            full_candidate_class=str(config.get("full_candidate_class", "VEVP")),
            reduced_candidates=dict(config.get("reduced_candidates", {})),
            reduced_overrides=tuple(config.get("reduced_overrides", ())),
        )
    raise ValueError(f"Unknown study_kind: {kind!r}")


def main() -> None:
    args = _arguments()
    source = args.config.resolve()
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or int(config.get("schema_version", -1)) != 2:
        raise ValueError("Study configuration must be a schema_version: 2 mapping")
    workers = args.workers if args.workers is not None else int(config.get("workers", 4))
    measurement = dict(config.get("measurement_grid", {}))
    if "config" in measurement:
        path = Path(measurement["config"])
        measurement["resolved_config"] = str(path if path.is_absolute() else (source.parent / path).resolve())
        config["measurement_grid"] = measurement
    design = _build(config, workers)
    design["configuration_source"] = str(source)
    design["configuration"] = config

    output = args.output_dir.resolve()
    tasks = output / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    for stale in tasks.glob("task_*.json"):
        stale.unlink()
    (output / "study_design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    for trial in design["trials"]:
        index = int(trial["task_index"])
        payload = {"schema_version": 2, "study_name": design["study_name"], **trial}
        (tasks / f"task_{index:03d}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    print(f"[STUDY DESIGN] {design['task_count']} tasks, {workers} workers: {output}")


if __name__ == "__main__":
    main()
