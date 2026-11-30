#!/usr/bin/env python3
"""Run one resumable task from a generated repeated-study design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--smoke", action="store_true", help="Use tiny CPU-safe numerical budgets")
    return parser.parse_args()


def _load(study_dir: Path, task_index: int) -> tuple[dict[str, object], dict[str, object]]:
    design = json.loads((study_dir / "study_design.json").read_text(encoding="utf-8"))
    task_file = study_dir / "tasks" / f"task_{task_index:03d}.json"
    task = json.loads(task_file.read_text(encoding="utf-8"))
    if int(task["task_index"]) != task_index or task["study_name"] != design["study_name"]:
        raise RuntimeError(f"Task/design identity mismatch: {task_file}")
    return design, task


def _complete(run_dir: Path) -> bool:
    manifest = run_dir / "run_manifest.json"
    if not manifest.is_file():
        return False
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return (
        payload.get("status") == "complete"
        and (run_dir / "03_distillation" / "final_response_metrics.json").is_file()
    )


def _latest_checkpoint(run_dir: Path, target_iterations: int) -> Path | None:
    candidates = sorted((run_dir / "03_distillation" / "checkpoints").glob("iteration_*"))
    valid = [
        path for path in candidates
        if (path / "training_state.pt").is_file()
        and (path / "checkpoint.json").is_file()
        and int(path.name.rsplit("_", 1)[-1]) <= target_iterations
    ]
    return valid[-1] if valid else None


def _run(command: list[str], *, label: str) -> None:
    print(f"[STUDY TASK] {label}", flush=True)
    print("[COMMAND] " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _pipeline_command(
    *, package: Path, run_dir: Path, task: dict[str, object], candidate: str,
    config: dict[str, object], smoke: bool,
) -> list[str]:
    seeds = task["seeds"]
    calibration = dict(config.get("calibration", {}))
    gp = dict(config.get("gp", {}))
    distillation = dict(config.get("distillation", {}))
    runtime = dict(config.get("runtime", {}))
    if smoke:
        calibration.update(starts=1, max_nfev=12)
        gp.update(starts=1, iterations=2)
        distillation.update(
            iterations=2,
            function_samples=4,
            normalization_samples=8,
            checkpoint_parameter_samples=8,
            checkpoint_interval=1,
        )
        runtime.update(device="cpu", dtype="float64", cuda_compile=False)
    iterations = int(distillation.get("iterations", 20_000))
    reciprocal = distillation.get("reciprocal_parameters", False)
    if not isinstance(reciprocal, bool):
        raise ValueError("distillation.reciprocal_parameters must be a boolean")
    command = [
        sys.executable,
        str(package / "scripts" / "run_full_pipeline.py"),
        "--output-dir", str(run_dir),
        "--truth-class", str(task["truth_class"]),
        "--candidate-class", candidate,
        "--measurement-grid-config", str(dict(config["measurement_grid"])["resolved_config"]),
        "--gp-observation-fraction", str(dict(config["coordinate_partition"])["gp_observation_fraction"]),
        "--observation-seed", str(seeds["observation_noise"]),
        "--calibration-seed", str(seeds["calibration"]),
        "--gp-seed", str(seeds["gp_optimization"]),
        "--nf-seed", str(seeds["nf"]),
        "--calibration-starts", str(calibration.get("starts", 8)),
        "--calibration-max-nfev", str(calibration.get("max_nfev", 800)),
        "--gp-starts", str(gp.get("starts", 5)),
        "--gp-iterations", str(gp.get("iterations", 250)),
        "--iterations", str(iterations),
        "--function-samples", str(distillation.get("function_samples", 512)),
        "--normalization-samples", str(distillation.get("normalization_samples", 32_768)),
        "--checkpoint-parameter-samples", str(distillation.get("checkpoint_parameter_samples", 8_192)),
        "--checkpoint-interval", str(distillation.get("checkpoint_interval", 1_000)),
        "--print-interval", str(distillation.get("print_interval", 100)),
        "--device", str(runtime.get("device", "cuda")),
        "--dtype", str(runtime.get("dtype", "float64")),
        "--reciprocal-parameters" if reciprocal else "--no-reciprocal-parameters",
    ]
    if bool(runtime.get("cuda_compile", True)) and not smoke:
        command.append("--cuda-compile")
    if bool(calibration.get("require_success", False)) and not smoke:
        command.append("--require-calibration-success")
    resume = _latest_checkpoint(run_dir, iterations)
    if resume is not None:
        command.extend(("--resume-from", str(resume)))
    return command


def _run_pipeline(
    *, package: Path, run_dir: Path, task: dict[str, object], candidate: str,
    config: dict[str, object], smoke: bool,
) -> None:
    if _complete(run_dir):
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        recorded = manifest["configuration"]["effective"]["distillation"].get("reciprocal_parameters", True)
        requested = dict(config.get("distillation", {})).get("reciprocal_parameters", False)
        if recorded != requested:
            raise RuntimeError("Completed run has a different reciprocal_parameters setting; use a new study directory")
        print(f"[STUDY TASK] already complete: {run_dir}", flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    _run(
        _pipeline_command(
            package=package, run_dir=run_dir, task=task,
            candidate=candidate, config=config, smoke=smoke,
        ),
        label=f"pipeline truth={task['truth_class']} candidate={candidate}",
    )
    if not _complete(run_dir):
        raise RuntimeError(f"Pipeline returned without a complete manifest: {run_dir}")


def _run_sobol(package: Path, run_dir: Path, config: dict[str, object], smoke: bool) -> Path:
    sobol = dict(config.get("sobol", {}))
    label = "scalar_ptime_st002_q10q90_N4096"
    output = run_dir / "04_sobol" / label
    summary = output / "sobol_summary.json"
    if summary.is_file() and json.loads(summary.read_text(encoding="utf-8")).get("status") == "complete":
        print(f"[STUDY TASK] Sobol already complete: {output}", flush=True)
        return output
    command = [
        sys.executable,
        str(package / "scripts" / "run_sobol_stage.py"),
        "--run-dir", str(run_dir),
        "--output-dir", str(output),
        "--base-samples", str(8 if smoke else sobol.get("base_samples", 4096)),
        "--lower-quantile", str(sobol.get("lower_quantile", .10)),
        "--upper-quantile", str(sobol.get("upper_quantile", .90)),
        "--threshold", str(sobol.get("threshold", .002)),
    ]
    _run(command, label="Sobol screening")
    return output


def main() -> None:
    args = _arguments()
    started = time.time()
    study_dir = args.study_dir.resolve()
    package = Path(__file__).resolve().parents[1]
    design, task = _load(study_dir, args.task_index)
    config = dict(design["configuration"])
    base = study_dir / "runs" / f"truth_{task['truth_class']}" / str(task["trial_label"])
    model_discovery = design["study_kind"] == "model_discovery_full_sobol_reduced"
    full_dir = base / ("full_candidate" if model_discovery else "final")
    full_candidate = str(task["full_candidate_class"])
    final_candidate = str(task["final_candidate_class"])

    _run_pipeline(
        package=package, run_dir=full_dir, task=task, candidate=full_candidate,
        config=config, smoke=args.smoke,
    )
    sobol_dir = None
    sobol_relevant_parameters = None
    final_dir = full_dir
    if bool(task.get("run_sobol", False)):
        sobol_dir = _run_sobol(package, full_dir, config, args.smoke)
        relevance = json.loads((sobol_dir / "relevant_parameters.json").read_text(encoding="utf-8"))
        sobol_relevant_parameters = [
            name for name, details in relevance["parameters"].items() if bool(details["relevant"])
        ]
    if model_discovery:
        final_dir = base / "reduced"
        _run_pipeline(
            package=package, run_dir=final_dir, task=task, candidate=final_candidate,
            config=config, smoke=args.smoke,
        )

    result = {
        "schema_version": 1,
        "status": "complete",
        "study_name": task["study_name"],
        "task_index": task["task_index"],
        "trial_index": task["trial_index"],
        "truth_class": task["truth_class"],
        "full_candidate_class": full_candidate,
        "final_candidate_class": final_candidate,
        "full_run_dir": str(full_dir.relative_to(package)),
        "sobol_dir": str(sobol_dir.relative_to(package)) if sobol_dir is not None else None,
        "sobol_relevant_parameters": sobol_relevant_parameters,
        "final_run_dir": str(final_dir.relative_to(package)),
        "elapsed_seconds": time.time() - started,
        "smoke": bool(args.smoke),
    }
    base.mkdir(parents=True, exist_ok=True)
    temporary = base / "task_result.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(base / "task_result.json")
    print(f"[STUDY TASK COMPLETE] {base / 'task_result.json'}", flush=True)


if __name__ == "__main__":
    main()
