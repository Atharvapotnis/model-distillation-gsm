#!/usr/bin/env python3
"""Plot integration and selected measurement grids for all protocol curves."""
from __future__ import annotations

import argparse
from pathlib import Path
from model_distillation_gsm.workflows import plot_measurement_grid


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement_grid_dir", type=Path)
    parser.add_argument("--output-stem", default="integration_and_measurement_grids")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    for destination in plot_measurement_grid(args.measurement_grid_dir, output_stem=args.output_stem):
        print(destination)


if __name__ == "__main__":
    main()
