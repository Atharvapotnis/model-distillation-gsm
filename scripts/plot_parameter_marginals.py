#!/usr/bin/env python3
"""Plot truth-marked parameter marginals from one distillation checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from model_distillation_gsm.workflows import plot_parameter_marginals

DEFAULT_TRUTH = dict(G=.7, G_mw_0=.28, g_mw_0=80., sigma_y=.035, H_iso=.1, H_kin=.16, eta_p=.3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--truth-json", type=Path)
    parser.add_argument("--output-stem", default="parameter_marginals")
    parser.add_argument("--bins", type=int, default=60)
    args = parser.parse_args()
    truth = dict(DEFAULT_TRUTH)
    if args.truth_json:
        truth.update({key: float(value) for key, value in json.loads(args.truth_json.read_text()).items()})
    for output in plot_parameter_marginals(
        args.checkpoint_dir, truth=truth, output_stem=args.output_stem, bins=args.bins
    ):
        print(output)


if __name__ == "__main__":
    main()
