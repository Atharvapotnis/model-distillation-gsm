"""Paper-style truth-marked material-parameter marginal figures."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


DEFAULT_PARAMETER_NAMES = ("G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso", "H_kin", "eta_p")
LABELS = {
    "G": r"$G\;[\mathrm{kN\,mm^{-2}}]$",
    "G_mw_0": r"$G_1\;[\mathrm{kN\,mm^{-2}}]$",
    "g_mw_0": r"$g_1\;[\mathrm{s}]$",
    "sigma_y": r"$\sigma_y\;[\mathrm{kN\,mm^{-2}}]$",
    "H_iso": r"$H_{\mathrm{iso}}\;[\mathrm{kN\,mm^{-2}}]$",
    "H_kin": r"$H_{\mathrm{kin}}\;[\mathrm{kN\,mm^{-2}}]$",
    "eta_p": r"$\eta_p\;[\mathrm{kN\,s\,mm^{-2}}]$",
}


def plot_parameter_marginals(
    checkpoint_dir: Path,
    *,
    truth: Mapping[str, float],
    parameter_names: Sequence[str] = DEFAULT_PARAMETER_NAMES,
    output_stem: str = "parameter_marginals",
    bins: int = 60,
) -> tuple[Path, Path]:
    """Plot central 95% marginal intervals and reference truths."""
    checkpoint = Path(checkpoint_dir).resolve()
    names = tuple(parameter_names)
    with np.load(checkpoint / "parameter_samples.npz") as payload:
        samples = np.asarray(payload["samples"], dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(names) or not np.isfinite(samples).all():
        raise ValueError(f"Expected finite samples with shape (n,{len(names)}), got {samples.shape}")
    missing = [name for name in names if name not in truth]
    if missing:
        raise ValueError(f"Missing reference truths for: {missing}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, columns = math.ceil(len(names)/3), min(3, len(names))
    figure, axes = plt.subplots(rows, columns, figsize=(8.2, 2.7*rows), constrained_layout=True)
    interval_handle = truth_handle = None
    axes_array = np.atleast_1d(axes).reshape(-1)
    for axis, name, values in zip(axes_array, names, samples.T, strict=False):
        lower, upper = np.quantile(values, [.025, .975], method="inverted_cdf")
        axis.hist(values, bins=bins, density=True, color="#4c78a8", alpha=.85, edgecolor="white")
        interval = axis.axvspan(lower, upper, color="#f2b134", alpha=.20, linewidth=0)
        axis.axvline(lower, color="#b77900", linewidth=1., linestyle=":")
        axis.axvline(upper, color="#b77900", linewidth=1., linestyle=":")
        truth_line = axis.axvline(float(truth[name]), color="#202020", linewidth=1.35, linestyle="--")
        interval_handle = interval if interval_handle is None else interval_handle
        truth_handle = truth_line if truth_handle is None else truth_handle
        axis.set_title(LABELS.get(name, name), fontsize=10)
        axis.set_ylabel("Marginal probability density", fontsize=9.5)
        axis.ticklabel_format(style="sci", axis="x", scilimits=(-3, 3), useMathText=True)
        axis.tick_params(axis="both", labelsize=9)
        axis.grid(True, alpha=.20)
    for axis in axes_array[len(names):]:
        axis.axis("off")
    figure.legend([interval_handle, truth_handle], ["Central 95% marginal interval", "Reference value"],
                  loc="upper center", bbox_to_anchor=(.5, -.015), ncol=2, frameon=False, fontsize=9.5)
    outputs = (checkpoint / f"{output_stem}.png", checkpoint / f"{output_stem}.pdf")
    figure.savefig(outputs[0], dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(outputs[1], bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return outputs
