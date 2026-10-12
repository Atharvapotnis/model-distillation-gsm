"""Calibrate full VEVP and derive F3 coordinates on the 100% query grid."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ..calibration import CalibrationConfig, CalibrationResult, calibrate_full_vevp, predict_curves
from ..features import F3_FEATURE_NAMES, extract_f3_features
from .measurement_dataset import CurveDataset


@dataclass(frozen=True)
class CurveFeatures:
    key: str
    measurement_indices: np.ndarray
    time: np.ndarray
    deterministic_stress: np.ndarray
    features: np.ndarray
    gp_training_local_indices: np.ndarray
    held_out_local_indices: np.ndarray


def calibrate_and_build_f3(datasets: tuple[CurveDataset, ...], config: CalibrationConfig = CalibrationConfig()) -> tuple[CalibrationResult, tuple[CurveFeatures, ...]]:
    calibration = calibrate_full_vevp(datasets, config)
    predictions = predict_curves(calibration.parameters, datasets)
    curves = []
    for data, stress in zip(datasets, predictions, strict=True):
        measurement = data.measurement_indices
        train_local = np.searchsorted(measurement, data.gp_training_indices)
        held_local = np.searchsorted(measurement, data.held_out_indices)
        time = data.integration_time[measurement]
        curves.append(CurveFeatures(data.key, measurement.copy(), time, stress, extract_f3_features(time, stress), train_local, held_local))
    return calibration, tuple(curves)


def export_calibrated_features(calibration: CalibrationResult, curves: tuple[CurveFeatures, ...], output_dir: Path) -> Path:
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for curve in curves:
        filename = f"{curve.key}_f3.npz"
        np.savez_compressed(output_dir/filename, measurement_indices=curve.measurement_indices, time=curve.time, deterministic_stress=curve.deterministic_stress, features=curve.features, feature_names=np.asarray(F3_FEATURE_NAMES), gp_training_local_indices=curve.gp_training_local_indices, held_out_local_indices=curve.held_out_local_indices)
        rows.append({"curve": curve.key, "file": filename, "query_points": len(curve.time), "gp_training_points": len(curve.gp_training_local_indices), "held_out_points": len(curve.held_out_local_indices)})
    manifest = {"calibration": {"parameter_names": list(calibration.parameter_names), "parameters": calibration.parameters.tolist(), "objective": calibration.objective, "success": calibration.success, "nfev": calibration.nfev, "start_objectives": calibration.start_objectives.tolist(), "message": calibration.message, "optimizer": "scipy.optimize.least_squares", "coordinates": "unbounded_log_parameters", "residual_scale_mode": "observed_rms_per_curve"}, "features": list(F3_FEATURE_NAMES), "feature_source": "calibrated full positive VEVP response", "curves": rows}
    path = output_dir/"calibration_f3_manifest.json"; path.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    return path
