"""Derived one-branch Maxwell relaxation fingerprint diagnostics."""

from __future__ import annotations

import numpy as np

DEFAULT_HOLD_TIMES = (15.0, 100.0, 120.0, 300.0)


def maxwell_fingerprint(samples, parameter_names, truth, hold_times=DEFAULT_HOLD_TIMES):
    """Evaluate R(t)=G+G1 exp(-t/g1) and its marginal 95% intervals."""
    names = tuple(parameter_names)
    required = ("G", "G_mw_0", "g_mw_0")
    missing = set(required).difference(names)
    if missing:
        raise ValueError(f"Maxwell fingerprint requires {required}; missing {sorted(missing)}")
    values = np.asarray(samples, float)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError("Parameter samples and names are misaligned")
    g, g1, tau = (values[:, names.index(name)] for name in required)
    times = np.asarray(hold_times, float)
    response = g[:, None] + g1[:, None] * np.exp(-times[None, :] / tau[:, None])
    truth_values = float(truth["G"]) + float(truth["G_mw_0"]) * np.exp(
        -times / float(truth["g_mw_0"])
    )
    lower, median, upper = np.quantile(response, [.025, .5, .975], axis=0)
    return {
        "definition": "R(t)=G+G_1 exp(-t/g_1)",
        "hold_times_seconds": times.tolist(),
        "truth": truth_values.tolist(),
        "median": median.tolist(),
        "lower_95": lower.tolist(),
        "upper_95": upper.tolist(),
        "covered_95": ((truth_values >= lower) & (truth_values <= upper)).tolist(),
    }
