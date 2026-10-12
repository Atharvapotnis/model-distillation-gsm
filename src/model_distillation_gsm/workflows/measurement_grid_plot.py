"""Standard measurement-grid diagnostic used by every full pipeline run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def plot_measurement_grid(measurement_grid_dir: Path, *, output_stem: str = "integration_and_measurement_grids") -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    root = Path(measurement_grid_dir).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    plot_dir = root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 3, figsize=(15.5, 10.5), constrained_layout=True)
    for axis, row in zip(axes.flat, manifest["curves"], strict=True):
        with np.load(root / row["file"]) as data:
            time = data["integration_time"]
            stress = data["clean_response"]
            selected = data["measurement_indices"]
        axis.plot(time, stress, color="0.25", linewidth=1.25, label="True response")
        axis.scatter(time, stress, s=10, color="0.72", edgecolors="none", alpha=0.8,
                     label="Integration grid", zorder=2)
        axis.scatter(time[selected], stress[selected], s=25, color="#d62728", edgecolors="white",
                     linewidths=0.35, label="Measurement/NF grid", zorder=3)
        axis.set_title(f"{row['curve']}  (integration={len(time)}, measurement={len(selected)})", fontsize=10)
        axis.set_xlabel("Time [s]")
        axis.set_ylabel(r"Stress $\sigma$")
        axis.grid(alpha=0.22, linewidth=0.6)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=False)
    figure.suptitle("Integration grid and selected measurement/NF grid for the nine protocols", fontsize=15, y=1.055)
    outputs = tuple(plot_dir / f"{output_stem}.{suffix}" for suffix in ("png", "pdf"))
    for destination in outputs:
        figure.savefig(destination, dpi=300 if destination.suffix == ".png" else None, bbox_inches="tight")
    plt.close(figure)
    return outputs
