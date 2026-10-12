"""Multistart least-squares calibration of the full positive VEVP model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import numpy as np

from ..mechanics import embed_parameters, solve_history
if TYPE_CHECKING:
    from ..workflows.measurement_dataset import CurveDataset

PARAMETER_NAMES = ("G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso", "H_kin", "eta_p")


@dataclass(frozen=True)
class CalibrationConfig:
    starts: int = 8
    max_nfev: int = 800
    seed: int = 0
    failure_residual: float = 1e6
    residual_scale_mode: str = "observed_rms"
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.starts < 1 or self.max_nfev < 1 or self.seed < 0:
            raise ValueError("starts/max_nfev must be positive and seed nonnegative")
        if self.residual_scale_mode != "observed_rms":
            raise ValueError("The paper calibration contract requires observed_rms residual scaling")


@dataclass(frozen=True)
class CalibrationResult:
    parameter_names: tuple[str, ...]
    parameters: np.ndarray
    objective: float
    residual: np.ndarray
    success: bool
    nfev: int
    start_objectives: np.ndarray
    start_parameters: np.ndarray
    message: str

    @property
    def parameter_map(self) -> dict[str, float]:
        return dict(zip(self.parameter_names, self.parameters, strict=True))


def _parameter_map(theta: np.ndarray) -> dict[str, float]:
    return dict(zip(PARAMETER_NAMES, np.asarray(theta, float), strict=True))


def predict_curves(theta: np.ndarray, datasets: Iterable[CurveDataset]) -> tuple[np.ndarray, ...]:
    """Integrate on each fine grid and return predictions on its full measurement grid."""
    parameters = embed_parameters("VEVP", _parameter_map(theta))
    return tuple(solve_history(data.integration_time, data.integration_strain, parameters, "PS" if data.key in {"T1", "T2", "T4"} else "UT").observable[data.measurement_indices] for data in datasets)


def _residual(theta: np.ndarray, datasets: tuple[CurveDataset, ...], failure: float) -> np.ndarray:
    try:
        predictions = predict_curves(theta, datasets)
        parts = []
        for data, prediction in zip(datasets, predictions, strict=True):
            local = np.searchsorted(data.measurement_indices, data.gp_training_indices)
            observed = data.noisy_response[data.gp_training_indices]
            # Reference F3 policy: one observed RMS scale per curve, evaluated
            # on the complete selected measurement grid before the 70% split.
            measurement_values = data.noisy_response[data.measurement_indices]
            scale = max(float(np.sqrt(np.mean(measurement_values**2))), 1e-12)
            parts.append((prediction[local] - observed) / scale)
        residual = np.concatenate(parts)
        if np.all(np.isfinite(residual)):
            return residual
    except (ValueError, FloatingPointError, OverflowError):
        pass
    count = sum(len(data.gp_training_indices) for data in datasets)
    return np.full(count, failure, dtype=float)


def calibrate_full_vevp(datasets: tuple[CurveDataset, ...], config: CalibrationConfig = CalibrationConfig()) -> CalibrationResult:
    """Fit seven positive parameters in unbounded logarithmic coordinates.

    Start zero is the neutral unit-scale vector. Remaining starts are sampled
    from N(0,4) in log space, so neither truth-centred starts nor finite bounds
    are used.
    """
    if not datasets:
        raise ValueError("At least one curve dataset is required")
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError("Positive VEVP calibration requires scipy") from exc
    rng = np.random.default_rng(config.seed)
    starts, objectives, best = [], [], None
    for index in range(config.starts):
        u0 = np.zeros(len(PARAMETER_NAMES)) if index == 0 else rng.normal(0., 4., len(PARAMETER_NAMES))
        starts.append(np.exp(u0))
        fun = lambda u: _residual(np.exp(np.clip(u, -700., 700.)), datasets, config.failure_residual)
        solver = least_squares(fun, u0, method="trf", max_nfev=config.max_nfev)
        theta = np.exp(np.clip(solver.x, -700., 700.)); residual = fun(solver.x)
        objective = .5 * float(residual @ residual); objectives.append(objective)
        if config.verbose:
            print(f"[calibration] start={index+1}/{config.starts} objective={objective:.8g} success={solver.success} nfev={solver.nfev}", flush=True)
        if best is None or objective < best[0]: best = (objective, theta, residual, solver)
    assert best is not None
    objective, theta, residual, solver = best
    return CalibrationResult(PARAMETER_NAMES, theta, objective, residual, bool(solver.success), int(solver.nfev), np.asarray(objectives), np.asarray(starts), str(solver.message))
