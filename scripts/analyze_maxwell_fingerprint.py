#!/usr/bin/env python3
"""Evaluate the four paper Maxwell fingerprints at a completed checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model_distillation_gsm.workflows import DEFAULT_HOLD_TIMES, maxwell_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    checkpoint = args.checkpoint
    if checkpoint is None:
        candidates = sorted((run / "03_distillation/checkpoints").glob("iteration_*"))
        if not candidates:
            raise FileNotFoundError("No distillation checkpoint found")
        checkpoint = candidates[-1]
    with np.load(checkpoint / "parameter_samples.npz", allow_pickle=False) as payload:
        samples = np.asarray(payload["samples"], float)
    result = maxwell_fingerprint(
        samples, manifest["candidate_parameter_names"], manifest["truth"], DEFAULT_HOLD_TIMES
    )
    output = args.output_dir or run / "04_maxwell_fingerprint"
    output.mkdir(parents=True, exist_ok=True)
    result.update(checkpoint=str(checkpoint), samples=int(len(samples)))
    (output / "maxwell_fingerprint.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fields = ("hold_time_seconds", "truth", "median", "lower_95", "upper_95", "covered_95")
    with (output / "maxwell_fingerprint.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for index, time in enumerate(result["hold_times_seconds"]):
            writer.writerow({"hold_time_seconds": time, **{name: result[name][index] for name in fields[1:]}})
    print(f"[MAXWELL FINGERPRINT] {sum(result['covered_95'])}/4 covered: {output}")


if __name__ == "__main__":
    main()
