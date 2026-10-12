"""Explicit 70/30 conditioning split over the selected measurement grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .measurement_grid import MeasurementGridSelection


@dataclass(frozen=True)
class GridPartition:
    measurement_indices: np.ndarray
    gp_training_indices: np.ndarray
    held_out_indices: np.ndarray
    posterior_query_indices: np.ndarray
    nf_training_indices: np.ndarray


def _even(indices: np.ndarray, count: int) -> np.ndarray:
    if count <= 0: return np.empty(0, dtype=int)
    positions = np.floor((np.arange(count)+.5)*len(indices)/count).astype(int)
    return indices[positions]


def partition_selected_grid(selection: MeasurementGridSelection, *, training_fraction: float = 0.70) -> GridPartition:
    """Zone-stratified split; endpoints train, all selected points remain query points."""
    selected = np.asarray(selection.selected_indices, int)
    if not 0 < training_fraction < 1 or len(selected) < 2:
        raise ValueError("training_fraction must be in (0,1) and at least two points are required")
    target_train = max(2, min(len(selected), int(np.rint(training_fraction*len(selected)))))
    target_holdout = len(selected)-target_train
    local = np.arange(len(selected)); candidates = local[1:-1]
    labels = selection.zone_labels[selected]
    groups = {z: candidates[labels[candidates] == z] for z in np.unique(labels[candidates])}
    n_candidates = sum(len(x) for x in groups.values())
    if target_holdout > n_candidates: raise ValueError("Cannot preserve endpoints at requested fraction")
    raw = {z: target_holdout*len(x)/n_candidates for z,x in groups.items()}
    counts = {z: int(np.floor(v)) for z,v in raw.items()}
    for z in sorted(groups, key=lambda z: (raw[z]-counts[z], len(groups[z]), z), reverse=True):
        if sum(counts.values()) == target_holdout: break
        counts[z] += 1
    held_local = np.sort(np.concatenate([_even(groups[z], counts[z]) for z in sorted(groups)])) if target_holdout else np.empty(0, int)
    train_local = np.asarray([i for i in local if i not in set(held_local)], int)
    measurement = selected.copy()
    return GridPartition(
        measurement,
        selected[train_local],
        selected[held_local],
        measurement.copy(),
        measurement.copy(),
    )
