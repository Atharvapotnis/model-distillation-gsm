#!/usr/bin/env python3
"""Build measurement data, calibrate full positive VEVP, and export F3 features."""

from __future__ import annotations

import argparse
from pathlib import Path

from model_distillation_gsm.calibration import CalibrationConfig
from model_distillation_gsm.config import load_measurement_grid_config
from model_distillation_gsm.workflows import build_measurement_datasets, calibrate_and_build_f3, export_calibrated_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--truth-class", choices=("E", "VE", "VEEP", "EVP", "VEVP"), default="VEVP")
    parser.add_argument("--observation-seed", type=int, default=1729)
    parser.add_argument("--calibration-seed", type=int, default=1729)
    parser.add_argument("--starts", type=int, default=8)
    parser.add_argument("--max-nfev", type=int, default=800)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--measurement-grid-config", type=Path, default=Path("configs/measurement_grid/spline_adaptive.yaml"))
    args = parser.parse_args()
    truth = dict(G=.7, G_mw_0=.28, g_mw_0=80., sigma_y=.035, H_iso=.1, H_kin=.16, eta_p=.3)
    _, integration, noise, selection, training_fraction = load_measurement_grid_config(args.measurement_grid_config)
    datasets = build_measurement_datasets(truth, truth_class=args.truth_class, observation_seed=args.observation_seed, integration=integration, noise=noise, selection=selection, training_fraction=training_fraction)
    result, curves = calibrate_and_build_f3(datasets, CalibrationConfig(starts=args.starts, max_nfev=args.max_nfev, seed=args.calibration_seed, verbose=args.verbose))
    path = export_calibrated_features(result, curves, args.output_dir)
    print(f"Wrote {path}")
    print("Best positive VEVP parameters:")
    for name, value in result.parameter_map.items(): print(f"  {name}: {value:.9g}")
    print(f"objective={result.objective:.9g}, success={result.success}, nfev={result.nfev}")


if __name__ == "__main__": main()
