"""Deterministic, strain-event-aware two-rate integration grids."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import Protocol, TestCurve


@dataclass(frozen=True)
class IntegrationGridConfig:
    history_intervals: int = 200
    change_intervals: int = 20
    hold_factor: float = 10.0
    min_hold_intervals: int = 4


def evaluate_strain_path(test: TestCurve, time: np.ndarray) -> np.ndarray:
    """Interpolate the canonical sampled strain path at arbitrary times."""
    query = np.asarray(time, float)
    if np.any(query < test.time[0]) or np.any(query > test.time[-1]):
        raise ValueError(f"Query points fall outside the path for {test.key}")
    return np.interp(query, test.time, test.strain)


def build_integration_grid(test: TestCurve, config: IntegrationGridConfig = IntegrationGridConfig()) -> TestCurve:
    duration = test.phases[-1].t_stop - test.phases[0].t_start
    values = np.asarray([x for p in test.phases for x in (p.value_start, p.value_stop)])
    rates = [abs(p.value_stop-p.value_start)/(p.t_stop-p.t_start) for p in test.phases if p.t_stop > p.t_start]
    amplitude, max_rate = float(np.ptp(values)), max(rates, default=0.)
    history_dt = duration / config.history_intervals
    change_dt = amplitude / max_rate / config.change_intervals if max_rate > 0 else history_dt
    active_dt = min(history_dt, change_dt)
    boundaries = np.unique(
        np.asarray(
            [test.time[0], test.time[-1]]
            + [x for phase in test.phases for x in (phase.t_start, phase.t_stop)],
            dtype=float,
        )
    )
    pieces: list[np.ndarray] = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        midpoint = 0.5 * (left + right)
        is_hold = any(
            phase.kind == "hold" and phase.t_start <= midpoint <= phase.t_stop
            for phase in test.phases
        )
        dt = active_dt * config.hold_factor if is_hold else active_dt
        n = max(1, int(np.ceil((right-left)/dt)))
        if is_hold:
            n = max(config.min_hold_intervals, n)
        part = np.linspace(left, right, n+1)
        pieces.append(part if not pieces else part[1:])
    time = np.concatenate(pieces)
    strain = evaluate_strain_path(test, time)
    return TestCurve(test.key, test.mode, time, strain, test.phases)


def build_protocol_grids(protocol: Protocol, config: IntegrationGridConfig = IntegrationGridConfig()) -> Protocol:
    return Protocol(protocol.name, tuple(build_integration_grid(test, config) for test in protocol.tests))
