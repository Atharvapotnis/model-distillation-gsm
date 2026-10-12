"""Deterministic task designs for the repeated paper studies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence


MODEL_CLASSES = ("E", "VE", "EVP", "VEEP", "VEVP")


@dataclass(frozen=True)
class SeedPolicy:
    """Independent, reproducible seed sequences used by every study trial."""

    root_base: int = 1729
    observation_base: int = 42000
    calibration_base: int = 1
    calibration_stride: int = 0
    gp_base: int = 52000
    nf_base: int = 1729

    def trial(self, index: int) -> dict[str, int]:
        if index < 0:
            raise ValueError("Trial index must be non-negative")
        return {
            "root": self.root_base + index,
            "observation_noise": self.observation_base + index,
            "calibration": self.calibration_base + self.calibration_stride * index,
            "gp_optimization": self.gp_base + index,
            "nf": self.nf_base + index,
        }


def build_fixed_truth_design(
    *,
    study_name: str,
    truth_class: str,
    trial_count: int,
    worker_count: int,
    seed_policy: SeedPolicy = SeedPolicy(),
    candidate_class: str | None = None,
    run_sobol: bool = False,
) -> dict[str, object]:
    """Build a fixed-truth repeated-calibration design without running it."""
    if not study_name.strip():
        raise ValueError("study_name must not be empty")
    if truth_class not in MODEL_CLASSES:
        raise ValueError(f"Unknown truth class: {truth_class}")
    if trial_count < 1 or worker_count < 1:
        raise ValueError("trial_count and worker_count must be positive")
    candidate = candidate_class or truth_class
    trials = []
    for index in range(trial_count):
        trials.append(
            {
                "task_index": index,
                "trial_index": index,
                "trial_label": f"trial_{index:03d}",
                "truth_class": truth_class,
                "full_candidate_class": candidate,
                "final_candidate_class": candidate,
                "run_sobol": bool(run_sobol),
                "worker_index": index % worker_count,
                "seeds": seed_policy.trial(index),
            }
        )
    return {
        "schema_version": 2,
        "study_name": study_name,
        "study_kind": "fixed_truth_repeated_seeds",
        "truth_class": truth_class,
        "trial_count": trial_count,
        "task_count": trial_count,
        "worker_count": worker_count,
        "assignment_rule": "task_index % worker_count",
        "seed_policy": asdict(seed_policy),
        "trials": trials,
    }


def build_model_discovery_design(
    *,
    study_name: str,
    truth_classes: Sequence[str],
    trials_per_truth: int,
    worker_count: int,
    seed_policy: SeedPolicy = SeedPolicy(),
    full_candidate_class: str = "VEVP",
    reduced_candidates: Mapping[str, str] | None = None,
    reduced_overrides: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """Build the full-candidate/Sobol/reduced-candidate discovery design."""
    if not study_name.strip():
        raise ValueError("study_name must not be empty")
    classes = tuple(str(value).upper() for value in truth_classes)
    if not classes or any(value not in MODEL_CLASSES for value in classes):
        raise ValueError(f"Invalid truth classes: {classes}")
    if trials_per_truth < 1 or worker_count < 1:
        raise ValueError("trials_per_truth and worker_count must be positive")
    reduced = {value: value for value in classes}
    if reduced_candidates:
        reduced.update({str(key).upper(): str(value).upper() for key, value in reduced_candidates.items()})
    overrides = {
        (str(item["truth_class"]).upper(), int(item["trial_index"])): str(item["candidate_class"]).upper()
        for item in reduced_overrides
    }
    trials = []
    task_index = 0
    # Interleave truth classes so each four-task wave uses the same paired seed
    # across E, VE, EVP, and VEEP.
    for trial_index in range(trials_per_truth):
        for truth_class in classes:
            final_candidate = overrides.get((truth_class, trial_index), reduced[truth_class])
            trials.append(
                {
                    "task_index": task_index,
                    "trial_index": trial_index,
                    "trial_label": f"trial_{trial_index:03d}",
                    "truth_class": truth_class,
                    "full_candidate_class": full_candidate_class,
                    "final_candidate_class": final_candidate,
                    "run_sobol": True,
                    "worker_index": task_index % worker_count,
                    "seeds": seed_policy.trial(trial_index),
                }
            )
            task_index += 1
    return {
        "schema_version": 2,
        "study_name": study_name,
        "study_kind": "model_discovery_full_sobol_reduced",
        "truth_classes": list(classes),
        "trials_per_truth": trials_per_truth,
        "trial_count": len(trials),
        "task_count": len(trials),
        "worker_count": worker_count,
        "assignment_rule": "task_index % worker_count",
        "seed_policy": asdict(seed_policy),
        "reduced_candidates": reduced,
        "reduced_overrides": list(reduced_overrides),
        "trials": trials,
    }
