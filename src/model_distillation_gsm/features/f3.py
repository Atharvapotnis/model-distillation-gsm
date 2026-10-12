"""Canonical F3 coordinates extracted from a calibrated VEVP response."""

from __future__ import annotations

import numpy as np

F3_FEATURE_NAMES = ("normalized_time", "vevp_stress", "vevp_stress_rate", "cumulative_stress_variation")


def extract_f3_features(time: np.ndarray, vevp_stress: np.ndarray) -> np.ndarray:
    time, stress = np.asarray(time, float).reshape(-1), np.asarray(vevp_stress, float).reshape(-1)
    if len(time) != len(stress) or len(time) == 0 or (len(time) > 1 and np.any(np.diff(time) <= 0)):
        raise ValueError("time/stress must be aligned nonempty vectors with increasing time")
    duration = max(float(time[-1]-time[0]), 1e-12)
    normalized_time = (time-time[0])/duration
    rate = np.zeros_like(stress) if len(time) < 2 else np.gradient(stress, time, edge_order=1)
    cumulative = np.zeros_like(stress)
    if len(time) > 1:
        cumulative[1:] = np.cumsum(.5*(np.abs(rate[1:])+np.abs(rate[:-1]))*np.diff(time))
    return np.column_stack((normalized_time, stress, rate, cumulative))
