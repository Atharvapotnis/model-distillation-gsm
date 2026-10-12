#!/usr/bin/env python3
"""Run scalar Saltelli/Sobol analysis on a completed clean distillation run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model_distillation_gsm.distillation import ReducedVEVPEvaluator
from model_distillation_gsm.workflows import load_measurement_datasets


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lower-quantile", type=float, default=.10)
    parser.add_argument("--upper-quantile", type=float, default=.90)
    parser.add_argument("--threshold", type=float, default=.002)
    return parser.parse_args()


def _physical_time_average(values, time):
    safe = np.where(np.isfinite(values), values, 0.)
    if len(time) == 1:
        return safe[0]
    return np.trapz(safe, x=time, axis=0) / float(time[-1]-time[0])


def main():
    args = _arguments()
    from SALib.analyze import sobol
    from SALib.sample import saltelli
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    run = args.run_dir.resolve()
    manifest = json.loads((run / "run_manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Run is not complete: {run}")
    checkpoints = sorted((run / "03_distillation" / "checkpoints").glob("iteration_*"))
    if not checkpoints:
        raise FileNotFoundError("No distillation checkpoints found")
    checkpoint = checkpoints[-1]
    with np.load(checkpoint / "parameter_samples.npz") as payload:
        posterior = np.asarray(payload["samples"], dtype=float)
    names = tuple(manifest.get("candidate_parameter_names", ("G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso", "H_kin", "eta_p")))
    candidate_class = str(manifest.get("candidate_class", "VEVP"))
    if posterior.shape[1] != len(names) or not np.isfinite(posterior).all():
        raise ValueError(f"Invalid final parameter samples: {posterior.shape}")
    bounds = np.quantile(posterior, [args.lower_quantile, args.upper_quantile], axis=0).T
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Sobol bounds are degenerate")
    problem = {"num_vars": len(names), "names": list(names), "bounds": bounds.tolist()}
    design = np.asarray(saltelli.sample(problem, args.base_samples, calc_second_order=False), dtype=float)
    datasets = load_measurement_datasets(run / "01_measurement_grid")
    evaluator = ReducedVEVPEvaluator(
        datasets,
        candidate_class=candidate_class,
        parameter_names=names if candidate_class == "CUSTOM" else None,
        device="cpu",
        dtype="float64",
    )
    outputs = np.empty((len(design), sum(evaluator.curve_sizes)), dtype=float)
    print(f"[SOBOL] run={run.name} checkpoint={checkpoint.name}", flush=True)
    print(f"[SOBOL] design={design.shape} response_dimension={outputs.shape[1]}", flush=True)
    for start in range(0, len(design), args.batch_size):
        stop = min(start+args.batch_size, len(design))
        with torch.no_grad():
            batch = torch.as_tensor(design[start:stop], dtype=torch.float64)
            outputs[start:stop] = evaluator(batch).cpu().numpy()
        if stop == len(design) or stop % (args.batch_size*16) == 0:
            print(f"[SOBOL] mechanics {stop}/{len(design)}", flush=True)

    curve_st, curve_s1, path_st, path_s1 = [], [], [], []
    offset = 0
    for index, (data, size) in enumerate(zip(datasets, evaluator.curve_sizes, strict=True), 1):
        local_st = np.empty((size, len(names))); local_s1 = np.empty_like(local_st)
        for point in range(size):
            result = sobol.analyze(problem, outputs[:, offset+point], calc_second_order=False, print_to_console=False)
            local_s1[point] = result["S1"]; local_st[point] = result["ST"]
        time = data.integration_time[data.measurement_indices]
        curve_s1.append(_physical_time_average(local_s1, time)); curve_st.append(_physical_time_average(local_st, time))
        path_s1.append(local_s1); path_st.append(local_st); offset += size
        print(f"[SOBOL] analyzed curve {index}/9 {data.key} points={size}", flush=True)
    curve_s1, curve_st = np.stack(curve_s1), np.stack(curve_st)
    aggregate_s1, aggregate_st = curve_s1.mean(axis=0), curve_st.mean(axis=0)
    output = args.output_dir.resolve(); (output / "plots").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "sobol_scalar_pathwise.npz", names=np.asarray(names),
                        curve_names=np.asarray([x.key for x in datasets]),
                        S1=np.asarray(path_s1, dtype=object), ST=np.asarray(path_st, dtype=object))
    with (output / "sobol_scalar_curve_averages.csv").open("w", newline="") as handle:
        writer=csv.writer(handle); writer.writerow(["curve", *[f"S1_{x}" for x in names], *[f"ST_{x}" for x in names]])
        for data,s1,st in zip(datasets,curve_s1,curve_st,strict=True): writer.writerow([data.key,*s1,*st])
    with (output / "sobol_scalar_class_aggregate.csv").open("w", newline="") as handle:
        writer=csv.writer(handle); writer.writerow(["parameter","S1","ST","relevant"])
        for name,s1,st in zip(names,aggregate_s1,aggregate_st,strict=True): writer.writerow([name,s1,st,bool(st>=args.threshold)])
    relevant={name:{"aggregate_ST":float(st),"relevant":bool(st>=args.threshold)} for name,st in zip(names,aggregate_st,strict=True)}
    (output / "relevant_parameters.json").write_text(json.dumps({"threshold":args.threshold,"parameters":relevant},indent=2)+"\n")
    summary={"status":"complete","source_run":str(run),"checkpoint":checkpoint.name,"candidate_class":candidate_class,"parameter_names":list(names),
             "bounds_quantiles":[args.lower_quantile,args.upper_quantile],"bounds":bounds.tolist(),
             "saltelli_base_samples":args.base_samples,"saltelli_rows":len(design),"calc_second_order":False,
             "aggregation":"equal_curve_physical_time","selection_threshold":args.threshold,
             "curve_points":{data.key:int(size) for data,size in zip(datasets,evaluator.curve_sizes,strict=True)},
             "aggregate_S1":aggregate_s1.tolist(),"aggregate_ST":aggregate_st.tolist()}
    (output / "sobol_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    order=np.argsort(aggregate_st)[::-1]; fig,ax=plt.subplots(figsize=(7.4,4.6),constrained_layout=True)
    ax.bar(np.arange(len(names)),aggregate_st[order],color="#4c78a8"); ax.axhline(args.threshold,color="#b22222",ls="--",lw=1.2,label=f"threshold={args.threshold:g}")
    ax.set_xticks(np.arange(len(names)),[names[i] for i in order],rotation=35,ha="right"); ax.set_yscale("log"); ax.set_ylabel("Physical-time-averaged total-order Sobol index"); ax.grid(axis="y",alpha=.2); ax.legend(frameon=False)
    fig.savefig(output/"plots/sobol_scalar_class_aggregate.png",dpi=300,bbox_inches="tight"); fig.savefig(output/"plots/sobol_scalar_class_aggregate.pdf",bbox_inches="tight"); plt.close(fig)
    print(f"[SOBOL COMPLETE] {output}", flush=True)


if __name__ == "__main__":
    main()
