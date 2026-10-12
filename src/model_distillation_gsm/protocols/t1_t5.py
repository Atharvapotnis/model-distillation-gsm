"""Canonical nine-curve T1--T5 virgin protocol from the paper."""

from __future__ import annotations

import numpy as np

from .types import Phase, Protocol, TestCurve


def _piecewise(key: str, mode: str, specs: list[tuple[str, str, float, float | None]]) -> TestCurve:
    t, value = 0.0, 0.0
    time_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    phases: list[Phase] = []
    for name, kind, duration, target in specs:
        end_value = value if target is None else target
        if kind == "ramp":
            q = np.linspace(0.0, 1.0, 11)
            phase_time = t + duration * q
            phase_value = value + 0.5 * (1.0 - np.cos(np.pi * q)) * (end_value - value)
        else:
            n_points = 9 if duration <= 10.0 else 17 if duration <= 80.0 else 33
            q = (10.0 ** np.linspace(0.0, 1.0, n_points) - 1.0) / 9.0
            phase_time = t + duration * q
            phase_value = np.full_like(phase_time, value)
        if time_parts:
            phase_time = phase_time[1:]
            phase_value = phase_value[1:]
        phases.append(
            Phase(
                name,
                kind,
                float(phase_time[0]),
                float(phase_time[-1]),
                float(phase_value[0]),
                float(phase_value[-1]),
            )
        )
        time_parts.append(phase_time)
        value_parts.append(phase_value)
        t += duration
        value = end_value
    return TestCurve(key, mode, np.concatenate(time_parts), np.concatenate(value_parts), tuple(phases))


def _t1() -> TestCurve:
    specs = []
    for i, a in enumerate((1e-4, 2.5e-4, 5e-4, 1e-3), 1):
        specs += [(f"T1 ramp {i}", "ramp", .25, a), (f"T1 unload {i}", "ramp", .25, 0.0), (f"T1 rest {i}", "hold", .25, None)]
    return _piecewise("T1", "PS", specs)


def _t2() -> TestCurve:
    specs = []
    for i, (a, hold, rest) in enumerate(zip((4e-4, 8e-4, 1.2e-3), (15., 100., 300.), (12., 20., 30.)), 1):
        specs += [(f"T2 ramp {i}", "ramp", 1., a), (f"T2 hold {i}", "hold", hold, None), (f"T2 unload {i}", "ramp", 1., 0.), (f"T2 rest {i}", "hold", rest, None)]
    specs += [("T2 reverse ramp", "ramp", 1., -8e-4), ("T2 reverse hold", "hold", 120., None), ("T2 reverse unload", "ramp", 1., 0.), ("T2 final rest", "hold", 20., None)]
    return _piecewise("T2", "PS", specs)


def _t3() -> TestCurve:
    specs = []
    for i, a in enumerate((3e-3, 6e-3, 1.2e-2, 1.8e-2, 2.2e-2, 2.6e-2), 1):
        specs += [(f"T3 ramp {i}", "ramp", 1.5, a), (f"T3 unload {i}", "ramp", 1., 0.), (f"T3 rest {i}", "hold", .25, None)]
    specs += [("T3 post-yield ramp", "ramp", 2.5, 2.8e-2), ("T3 post-yield hold", "hold", 4., None)]
    return _piecewise("T3", "UT", specs)


def _t4() -> TestCurve:
    raw = [("prestrain ramp","ramp",2.,2.2e-2),("prestrain hold","hold",1.,None),("unload","ramp",1.,0.),("reverse ramp","ramp",2.,-2e-2),("reverse hold","hold",1.,None),("reload ramp","ramp",2.,1.8e-2),("reload hold","hold",1.,None),("second reverse","ramp",1.5,-1.6e-2),("second reverse hold","hold",.75,None),("final reload","ramp",1.5,1.2e-2),("final unload","ramp",1.,0.)]
    return _piecewise("T4", "PS", [(f"T4 {a}", b, c, d) for a,b,c,d in raw])


def _t5(index: int, duration: float) -> TestCurve:
    label = f"{duration:g}".replace(".", "p")
    key = f"T5_virgin_R{index}_{label}s"
    ramp_time = np.linspace(0.0, duration, 65)
    ramp_value = 3e-2 * ramp_time / duration
    anchors = np.asarray((0., .005, .01, .02, .05, .1, .2, .5, 1., 2., 3., 4., 5., 6., 7., 8.))
    hold_parts = [np.linspace(left, right, 3)[:-1] for left, right in zip(anchors[:-1], anchors[1:])]
    hold_offsets = np.unique(np.r_[np.concatenate(hold_parts), 8.0])
    time = np.r_[ramp_time, duration + hold_offsets[1:]]
    strain = np.r_[ramp_value, np.full(hold_offsets.size - 1, 3e-2)]
    phases = (
        Phase(f"{key} virgin constant-rate ramp", "ramp", 0., duration, 0., 3e-2),
        Phase(f"{key} peak hold", "hold", duration, duration + 8., 3e-2, 3e-2),
    )
    return TestCurve(key, "UT", time, strain, phases)


def build_t1_t5_virgin_protocol() -> Protocol:
    tests = (_t1(), _t2(), _t3(), _t4(), *(_t5(i, d) for i, d in enumerate((.05, .2, .75, 3., 12.), 1)))
    return Protocol("inc_ps_protocol_t5_virgin", tests)
