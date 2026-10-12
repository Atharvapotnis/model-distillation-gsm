#!/usr/bin/env python3
"""Build and export the canonical nine-curve measurement-grid dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from model_distillation_gsm.config import load_measurement_grid_config
from model_distillation_gsm.workflows import build_measurement_datasets, export_measurement_datasets, plot_measurement_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--truth-class", choices=("E", "VE", "VEEP", "EVP", "VEVP"), default="VEVP")
    parser.add_argument("--observation-seed", type=int, default=1729)
    parser.add_argument("--config", type=Path, default=Path("configs/measurement_grid/spline_adaptive.yaml"))
    args = parser.parse_args()
    truth = dict(G=.7, G_mw_0=.28, g_mw_0=80., sigma_y=.035, H_iso=.1, H_kin=.16, eta_p=.3)
    config, integration, noise, selection, training_fraction = load_measurement_grid_config(args.config)
    datasets = build_measurement_datasets(
        truth,
        truth_class=args.truth_class,
        observation_seed=args.observation_seed,
        integration=integration, noise=noise, selection=selection,
        training_fraction=training_fraction,
    )
    manifest = export_measurement_datasets(datasets, args.output_dir, metadata={"truth_class": args.truth_class, "observation_root_seed": args.observation_seed, "posterior_kind": "latent", "measurement_grid_method": "spline_gradient_adaptive", "configuration_source": config["_source"]})
    print(f"Wrote {manifest}")
    for plot in plot_measurement_grid(args.output_dir):
        print(f"Wrote {plot}")
    for row in datasets:
        print(f"{row.key}: integration={len(row.integration_time)}, measurement={len(row.measurement_indices)}, GP={len(row.gp_training_indices)}, held-out={len(row.held_out_indices)}, NF={len(row.nf_training_indices)}")


if __name__ == "__main__":
    main()
