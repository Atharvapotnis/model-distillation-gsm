"""Closed-form small-strain incompressible GSM update (NumPy reference)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

LoadingCase = Literal["UT", "EBT", "PS"]


@dataclass(frozen=True)
class GSMParameters:
    G: float
    G_mw: np.ndarray
    g_mw: np.ndarray
    sigma_y: float
    eta_p: float
    H_iso: float
    H_kin: float

    def __post_init__(self) -> None:
        if len(np.atleast_1d(self.G_mw)) != len(np.atleast_1d(self.g_mw)):
            raise ValueError("G_mw and g_mw must contain the same number of branches")
        if self.G <= 0 or np.any(np.asarray(self.G_mw) < 0) or np.any(np.asarray(self.g_mw) <= 0):
            raise ValueError("Elastic moduli must be nonnegative and relaxation times positive")


@dataclass
class State:
    alpha_mw: np.ndarray
    alpha_I: np.ndarray
    alpha_II: float
    alpha_III: np.ndarray


@dataclass(frozen=True)
class HistoryResult:
    time: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    observable: np.ndarray
    plastic_increment: np.ndarray
    states: tuple[State, ...]


def _dev(a: np.ndarray) -> np.ndarray:
    return a - np.trace(a) * np.eye(3) / 3.0


def _strain_tensor(value: float, case: LoadingCase) -> np.ndarray:
    if case == "UT":
        return np.diag([value, -0.5 * value, -0.5 * value])
    if case == "EBT":
        return np.diag([value, value, -2.0 * value])
    if case == "PS":
        return np.diag([value, -value, 0.0])
    raise ValueError(f"Unknown loading case {case!r}")


def _initial(params: GSMParameters) -> State:
    return State(np.zeros((len(np.atleast_1d(params.G_mw)), 3, 3)), np.zeros((3, 3)), 0.0, np.zeros((3, 3)))


def _step(strain: np.ndarray, dt: float, old: State, p: GSMParameters) -> tuple[np.ndarray, State, float]:
    gm, tau = np.asarray(p.G_mw, float), np.asarray(p.g_mw, float)
    e = _dev(strain - old.alpha_I)
    ratios = np.zeros_like(tau) if dt <= 0 else dt / tau
    alpha_mw = (old.alpha_mw + ratios[:, None, None] * e) / (1.0 + ratios[:, None, None])
    scales = 1.0 / (1.0 + ratios)
    gbar = p.G + float(np.sum(gm * scales))
    trial = 2.0 * gbar * e - np.sum(2.0 * gm[:, None, None] * scales[:, None, None] * old.alpha_mw, axis=0)
    shifted = trial - p.H_kin * old.alpha_III
    norm = float(np.linalg.norm(shifted))
    yield_value = np.sqrt(1.5) * norm - p.sigma_y - p.H_iso * old.alpha_II
    if yield_value <= 0 or dt <= 0:
        return _dev(trial), State(alpha_mw, old.alpha_I.copy(), old.alpha_II, old.alpha_III.copy()), 0.0
    denominator = np.sqrt(2 / 3) * (p.eta_p / dt + p.H_iso) + np.sqrt(1.5) * (2 * gbar + p.H_kin)
    delta_gamma = yield_value / denominator
    delta = delta_gamma * shifted / norm
    # The Maxwell trial state was formed using the old plastic strain.  Once
    # the return mapping supplies ``delta``, enforce the fully implicit
    # Maxwell evolution at the corrected plastic strain (paper Appendix,
    # corrected Maxwell update).
    alpha_mw = alpha_mw - (ratios / (1.0 + ratios))[:, None, None] * delta
    state = State(alpha_mw, _dev(old.alpha_I + delta), old.alpha_II + np.sqrt(2 / 3) * delta_gamma, _dev(old.alpha_III + delta))
    return _dev(trial - 2.0 * gbar * delta), state, float(delta_gamma)


def solve_history(time: np.ndarray, amplitude: np.ndarray, params: GSMParameters, case: LoadingCase) -> HistoryResult:
    """Solve one independent experiment; no state is shared between curves."""
    time, amplitude = np.asarray(time, float), np.asarray(amplitude, float)
    if time.ndim != 1 or amplitude.shape != time.shape or len(time) == 0 or np.any(np.diff(time) <= 0):
        raise ValueError("time/amplitude must be equal nonempty vectors with strictly increasing time")
    state = _initial(params)
    strains, stresses, observables, increments, states = [], [], [], [], []
    for i, value in enumerate(amplitude):
        strain = _strain_tensor(float(value), case)
        dev_stress, state, increment = _step(strain, 0.0 if i == 0 else time[i] - time[i - 1], state, params)
        pressure = dev_stress[1, 1] if case == "UT" else dev_stress[2, 2]
        stress = dev_stress - pressure * np.eye(3)
        observable = stress[0, 0] - stress[1, 1] if case == "PS" else (stress[:2, :2].diagonal() if case == "EBT" else stress[0, 0])
        strains.append(strain); stresses.append(stress); observables.append(observable); increments.append(increment)
        states.append(State(state.alpha_mw.copy(), state.alpha_I.copy(), state.alpha_II, state.alpha_III.copy()))
    return HistoryResult(time, np.asarray(strains), np.asarray(stresses), np.asarray(observables), np.asarray(increments), tuple(states))
