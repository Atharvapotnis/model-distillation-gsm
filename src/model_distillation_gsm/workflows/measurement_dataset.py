"""End-to-end construction of the paper measurement-grid data contract."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from ..data import (
    NoiseConfig,
    SplineSelectionConfig,
    partition_selected_grid,
    sample_observations,
    select_measurement_grid,
    spawn_observation_streams,
)
from ..mechanics import embed_parameters, solve_history
from ..protocols import IntegrationGridConfig, build_protocol_grids, build_t1_t5_virgin_protocol


@dataclass(frozen=True)
class CurveDataset:
    key: str
    integration_time: np.ndarray
    integration_strain: np.ndarray
    clean_response: np.ndarray
    noisy_response: np.ndarray
    noise_stddev: np.ndarray
    relative_noise_stddev: float
    noise_floor_fraction_of_peak: float
    spline_response: np.ndarray
    normalized_score: np.ndarray
    zone_labels: np.ndarray
    measurement_indices: np.ndarray
    gp_training_indices: np.ndarray
    held_out_indices: np.ndarray
    posterior_query_indices: np.ndarray
    nf_training_indices: np.ndarray
    observation_stream_index: np.ndarray = field(default_factory=lambda: np.asarray(-1, dtype=np.int64))


def build_measurement_datasets(
    truth: Mapping[str, float], *, truth_class: str = "VEVP", observation_seed: int = 1729,
    integration: IntegrationGridConfig = IntegrationGridConfig(), noise: NoiseConfig = NoiseConfig(),
    selection: SplineSelectionConfig = SplineSelectionConfig(),
    training_fraction: float = .70,
) -> tuple[CurveDataset, ...]:
    """Build all nine curves; each starts from a fresh zero internal state."""
    if not isinstance(selection, SplineSelectionConfig):
        raise TypeError("The paper strategy requires SplineSelectionConfig")
    parameters = embed_parameters(truth_class, truth)
    curves = build_protocol_grids(build_t1_t5_virgin_protocol(), integration)
    curve_streams = spawn_observation_streams(observation_seed, len(curves.tests))
    datasets = []
    for stream_index, (curve, stream) in enumerate(zip(curves.tests, curve_streams, strict=True)):
        clean = solve_history(curve.time, curve.strain, parameters, curve.mode).observable
        if clean.ndim != 1:
            raise ValueError(f"Paper protocol expects one observable for {curve.key}")
        observed, stddev = sample_observations(clean, rng=stream, config=noise)
        chosen = select_measurement_grid(curve.time, observed, stddev, mandatory_times=curve.event_times, config=selection)
        split = partition_selected_grid(chosen, training_fraction=training_fraction)
        datasets.append(CurveDataset(curve.key, curve.time, curve.strain, clean, observed, stddev, noise.relative_stddev, noise.floor_fraction_of_peak, chosen.spline_response, chosen.normalized_score, chosen.zone_labels, split.measurement_indices, split.gp_training_indices, split.held_out_indices, split.posterior_query_indices, split.nf_training_indices, np.asarray(stream_index, dtype=np.int64)))
    return tuple(datasets)


def export_measurement_datasets(datasets: tuple[CurveDataset, ...], output_dir: Path, *, metadata: Mapping[str, object]) -> Path:
    """Write measurement-grid arrays and a manifest; indices refer to integration arrays."""
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for data in datasets:
        filename = f"{data.key}_measurement_grid.npz"
        np.savez_compressed(output_dir / filename, **{name: value for name, value in vars(data).items() if name != "key"})
        rows.append({"curve": data.key, "file": filename, "observation_stream_index": int(data.observation_stream_index), "integration_points": len(data.integration_time), "measurement_points": len(data.measurement_indices), "gp_training_points": len(data.gp_training_indices), "held_out_points": len(data.held_out_indices), "posterior_query_points": len(data.posterior_query_indices), "nf_training_points": len(data.nf_training_indices)})
    manifest = {**dict(metadata), "observation_noise_streams": "independent SeedSequence-spawned stream per protocol curve", "coordinate_contract": {"calibration_and_gp": "gp_training_indices (70% zone-stratified)", "held_out_diagnostics": "held_out_indices (30%)", "gp_posterior_and_nf": "measurement_indices (100%)"}, "curves": rows}
    path = output_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def load_measurement_datasets(measurement_grid_dir: Path) -> tuple[CurveDataset, ...]:
    """Reload the exact saved coordinates used by a completed run."""
    root = Path(measurement_grid_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    datasets = []
    required_fields = {item.name for item in fields(CurveDataset)} - {"key"}
    for row in manifest["curves"]:
        with np.load(root / row["file"], allow_pickle=False) as payload:
            available = set(payload.files)
            missing = required_fields - available
            unexpected = available - required_fields
            if missing or unexpected:
                raise ValueError(
                    f"Measurement dataset schema mismatch for {row['file']}: "
                    f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
                )
            values = {name: np.asarray(payload[name]) for name in required_fields}
        datasets.append(CurveDataset(key=str(row["curve"]), **values))
    return tuple(datasets)
