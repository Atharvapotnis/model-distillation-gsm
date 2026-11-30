#!/usr/bin/env python3
"""Run the paper pipeline from synthetic observations through NF checkpoints."""
from __future__ import annotations

import argparse
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import numpy as np

from model_distillation_gsm.calibration import CalibrationConfig
from model_distillation_gsm.config import load_measurement_grid_config, load_production_config
from model_distillation_gsm.distillation import REDUCED_PARAMETER_FIELDS, ReducedVEVPEvaluator, DistillationConfig, train_distillation
from model_distillation_gsm.gp import ExactGPConfig
from model_distillation_gsm.mechanics import embed_parameters
from model_distillation_gsm.workflows import (build_measurement_datasets, calibrate_and_build_f3,
    export_calibrated_features, export_measurement_datasets, fit_nine_f3_gps,
    plot_parameter_marginals, plot_measurement_grid, DEFAULT_HOLD_TIMES, maxwell_fingerprint)

DEFAULT_TRUTH=dict(G=.7,G_mw_0=.28,g_mw_0=80.,sigma_y=.035,H_iso=.1,H_kin=.16,eta_p=.3)


def _runtime_versions():
    packages = ("numpy", "scipy", "torch", "gpytorch", "normflows", "SALib", "matplotlib", "PyYAML")
    resolved = {}
    for package in packages:
        try:
            resolved[package] = version(package)
        except PackageNotFoundError:
            resolved[package] = "not-installed"
    return {"python": platform.python_version(), "packages": resolved}

def _arguments():
    bootstrap=argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config",type=Path)
    known,_=bootstrap.parse_known_args()
    production=load_production_config(known.config) if known.config else None
    cal=dict(production.get("calibration",{})) if production else {}
    gp=dict(production.get("gp",{})) if production else {}
    dist=dict(production.get("distillation",{})) if production else {}
    runtime=dict(production.get("runtime",{})) if production else {}
    seeds=dict(production.get("seeds",{})) if production else {}
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,help="Authoritative production YAML; explicit CLI options override it")
    p.add_argument("--measurement-grid-config",type=Path,default=Path(production["_measurement_grid_source"]) if production else None)
    p.add_argument("--gp-observation-fraction",type=float,default=None)
    p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--truth-class",choices=("E","VE","VEEP","EVP","VEVP"),default=production.get("truth_class","VEVP") if production else "VEVP"); p.add_argument("--truth-json",type=Path)
    p.add_argument("--candidate-class",choices=tuple(REDUCED_PARAMETER_FIELDS),default="VEVP")
    p.add_argument("--candidate-parameters", help="Comma-separated custom subset of the seven VEVP parameters; overrides --candidate-class")
    p.add_argument("--observation-seed",type=int,default=seeds.get("observation",1729)); p.add_argument("--calibration-seed",type=int,default=seeds.get("calibration",1729)); p.add_argument("--gp-seed",type=int,default=seeds.get("gp",1729)); p.add_argument("--nf-seed",type=int,default=seeds.get("nf",1729))
    p.add_argument("--calibration-starts",type=int,default=cal.get("starts",8)); p.add_argument("--calibration-max-nfev",type=int,default=cal.get("max_nfev",800)); p.add_argument("--gp-starts",type=int,default=gp.get("starts",5)); p.add_argument("--gp-iterations",type=int,default=gp.get("iterations",250))
    p.add_argument("--iterations",type=int,default=dist.get("iterations",20_000)); p.add_argument("--function-samples",type=int,default=dist.get("function_samples",512)); p.add_argument("--normalization-samples",type=int,default=dist.get("normalization_samples",32_768)); p.add_argument("--checkpoint-parameter-samples",type=int,default=dist.get("checkpoint_parameter_samples",8_192))
    p.add_argument("--checkpoint-interval",type=int,default=dist.get("checkpoint_interval",1_000)); p.add_argument("--print-interval",type=int,default=dist.get("print_interval",100)); p.add_argument("--flow-layers",type=int,default=dist.get("flow_layers",4)); p.add_argument("--flow-learning-rate",type=float,default=dist.get("flow_learning_rate",5e-4)); p.add_argument("--flow-learning-rate-decay",type=float,default=dist.get("flow_learning_rate_decay",.9999)); p.add_argument("--critic-learning-rate",type=float,default=dist.get("critic_learning_rate",1e-4)); p.add_argument("--device",choices=("cpu","cuda"),default=runtime.get("device","cuda")); p.add_argument("--dtype",choices=("float32","float64"),default=runtime.get("dtype","float64"))
    p.add_argument("--pointwise-normalization",action=argparse.BooleanOptionalAction,default=dist.get("normalization","pointwise")=="pointwise")
    p.add_argument("--reciprocal-parameters", action=argparse.BooleanOptionalAction,
                   default=dist.get("reciprocal_parameters", False),
                   help="Use exp(-z) for sigma_y and g_mw_0; disable to use exp(z) for all parameters")
    p.add_argument("--cuda-compile",action=argparse.BooleanOptionalAction,default=runtime.get("compile",False)); p.add_argument("--require-calibration-success",action=argparse.BooleanOptionalAction,default=cal.get("require_success",False)); p.add_argument("--resume-from",type=Path); p.add_argument("--smoke-resume-split",type=int,default=0)
    args=p.parse_args()
    args.production_config=production
    return args

def _truth(args):
    supplied = dict(DEFAULT_TRUTH)
    if args.production_config:
        supplied.update(args.production_config.get("truth",{}))
    if args.truth_json is not None:
        supplied.update(json.loads(args.truth_json.read_text(encoding="utf-8")))
    embedded = embed_parameters(args.truth_class, supplied)
    return {
        "G": float(embedded.G),
        "G_mw_0": float(embedded.G_mw[0]),
        "g_mw_0": float(embedded.g_mw[0]),
        "sigma_y": float(embedded.sigma_y),
        "H_iso": float(embedded.H_iso),
        "H_kin": float(embedded.H_kin),
        "eta_p": float(embedded.eta_p),
    }

def _candidate_parameters(args):
    if not args.candidate_parameters:
        return None
    return tuple(name.strip() for name in args.candidate_parameters.split(",") if name.strip())

def _finite_gradient_check(evaluator,parameters,device,dtype,samples):
    import torch
    tdtype=torch.float32 if dtype=="float32" else torch.float64
    value=torch.as_tensor(parameters,device=device,dtype=tdtype).repeat(samples,1).requires_grad_(True); response=evaluator(value); response.square().mean().backward()
    passed=bool(torch.isfinite(response).all() and value.grad is not None and torch.isfinite(value.grad).all())
    if not passed: raise RuntimeError("Non-finite response or constitutive gradient")
    return {"passed":passed,"response_shape":list(response.shape),"gradient_norm":float(value.grad.norm().detach().cpu())}


def _metrics(truth, mean, lower, upper):
    truth = np.asarray(truth, float)
    mean = np.asarray(mean, float)
    scale = max(float(np.max(np.abs(truth))), 1e-12)
    squared_error = np.sum((mean-truth)**2)
    total = np.sum((truth-truth.mean())**2)
    rmse=float(np.sqrt(np.mean((mean-truth)**2)))
    return {
        "coverage_95_percent": 100.0*float(np.mean((truth >= lower) & (truth <= upper))),
        "rmse": rmse,
        "peak_absolute_truth": scale,
        "nrmse_peak": rmse/scale,
        "r2": float(1.0-squared_error/total) if total > 0 else None,
        "points": int(len(truth)),
    }


def _curve_average(rows, source, name):
    values=[row[source][name] for row in rows if row[source][name] is not None]
    return float(np.mean(values)) if values else None


def _final_response_diagnostics(*, sampler, evaluator, datasets, checkpoint, output_dir, batch_size):
    import torch
    truth_blocks = [data.clean_response[data.measurement_indices] for data in datasets]
    gp_mean_blocks, gp_lower_blocks, gp_upper_blocks = [], [], []
    for model, query in zip(sampler.models, sampler.query_features, strict=True):
        mean, std = model.latent_moments(query)
        gp_mean_blocks.append(mean); gp_lower_blocks.append(mean-1.96*std); gp_upper_blocks.append(mean+1.96*std)
    with np.load(checkpoint/"parameter_samples.npz", allow_pickle=False) as payload:
        parameters = np.asarray(payload["samples"], float)
    responses=[]
    tdtype=torch.float32 if evaluator.full.dtype=="float32" else torch.float64
    reuse_training_graph = bool(getattr(evaluator, "compile_active", False))
    print(f"[DIAGNOSTICS] evaluating {len(parameters)} NF samples; batch_size={batch_size}; reuse_training_graph={reuse_training_graph}", flush=True)
    for start in range(0,len(parameters),batch_size):
        batch = parameters[start:start+batch_size]
        count = len(batch)
        # Preserve training's shape and autograd guards to reuse its compiled forward.
        if reuse_training_graph and count < batch_size:
            batch = np.pad(batch, ((0, batch_size-count), (0, 0)), mode="edge")
        with torch.set_grad_enabled(reuse_training_graph):
            value=torch.as_tensor(batch,device=evaluator.full.device,dtype=tdtype).requires_grad_(reuse_training_graph)
            responses.append(evaluator(value).detach().cpu().numpy()[:count])
        print(f"[DIAGNOSTICS] NF responses {start+count}/{len(parameters)}", flush=True)
    nf_samples=np.concatenate(responses,axis=0)
    nf_mean=nf_samples.mean(axis=0); nf_lower,nf_upper=np.quantile(nf_samples,[.025,.975],axis=0)
    truth=np.concatenate(truth_blocks); gp_mean=np.concatenate(gp_mean_blocks); gp_lower=np.concatenate(gp_lower_blocks); gp_upper=np.concatenate(gp_upper_blocks)
    sizes=[len(block) for block in truth_blocks]; rows=[]; start=0
    for data,size in zip(datasets,sizes,strict=True):
        stop=start+size
        rows.append({"curve":data.key,"gp":_metrics(truth[start:stop],gp_mean[start:stop],gp_lower[start:stop],gp_upper[start:stop]),"nf":_metrics(truth[start:stop],nf_mean[start:stop],nf_lower[start:stop],nf_upper[start:stop])})
        start=stop
    summary={"definition":{"coverage":"fraction of complete measurement-grid truth inside the pointwise 95% interval","rmse":"root mean squared error in stress units","peak_absolute_truth":"maximum absolute true stress on the evaluated coordinates","nrmse_peak":"RMSE divided by maximum absolute true stress on the evaluated coordinates","r2":"1-SSE/SST"},"curves":rows,"point_weighted":{"gp":_metrics(truth,gp_mean,gp_lower,gp_upper),"nf":_metrics(truth,nf_mean,nf_lower,nf_upper)},"equal_curve":{"gp":{name:_curve_average(rows,"gp",name) for name in ("coverage_95_percent","rmse","peak_absolute_truth","nrmse_peak","r2")},"nf":{name:_curve_average(rows,"nf",name) for name in ("coverage_95_percent","rmse","peak_absolute_truth","nrmse_peak","r2")}}}
    output_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output_dir/"final_response_bands.npz",truth=truth,gp_mean=gp_mean,gp_lower_95=gp_lower,gp_upper_95=gp_upper,nf_mean=nf_mean,nf_lower_95=nf_lower,nf_upper_95=nf_upper,curve_names=np.asarray([data.key for data in datasets]),curve_sizes=np.asarray(sizes))
    path=output_dir/"final_response_metrics.json"; path.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return path,summary


def _maxwell_diagnostics(checkpoint, parameter_names, truth, output_dir):
    if not {"G","G_mw_0","g_mw_0"}.issubset(parameter_names):
        return None
    with np.load(checkpoint/"parameter_samples.npz",allow_pickle=False) as payload:
        samples=np.asarray(payload["samples"],float)
    result=maxwell_fingerprint(samples,parameter_names,truth,DEFAULT_HOLD_TIMES)
    result.update(checkpoint=str(checkpoint),samples=int(len(samples)))
    path=output_dir/"maxwell_fingerprint.json"
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return path

def main():
    args=_arguments()
    if args.device=="cpu" and args.cuda_compile: raise ValueError("--cuda-compile requires --device cuda")
    if args.smoke_resume_split and not 0<args.smoke_resume_split<args.iterations: raise ValueError("Invalid --smoke-resume-split")
    args.output_dir.mkdir(parents=True,exist_ok=True); truth=_truth(args)
    measurement_source=args.measurement_grid_config or Path(__file__).resolve().parents[1]/"configs/measurement_grid/spline_adaptive.yaml"
    measurement_cfg,integration_cfg,noise_cfg,selection_cfg,training_fraction=load_measurement_grid_config(measurement_source)
    if args.gp_observation_fraction is not None: training_fraction=args.gp_observation_fraction
    print(f"[PIPELINE 1/6] nine measurement grids; truth={args.truth_class}, observation_seed={args.observation_seed}",flush=True)
    datasets=build_measurement_datasets(truth,truth_class=args.truth_class,observation_seed=args.observation_seed,integration=integration_cfg,noise=noise_cfg,selection=selection_cfg,training_fraction=training_fraction)
    measurement_manifest=export_measurement_datasets(datasets,args.output_dir/"01_measurement_grid",metadata={"truth_class":args.truth_class,"truth":truth,"observation_root_seed":args.observation_seed,"posterior_kind":"latent","measurement_grid_method":"spline_gradient_adaptive","configuration_source":measurement_cfg["_source"],"configuration":measurement_cfg})
    measurement_plots=plot_measurement_grid(args.output_dir/"01_measurement_grid")
    print(f"[PIPELINE] measurement-grid plots: {', '.join(str(path) for path in measurement_plots)}",flush=True)
    measurement_points=sum(len(x.measurement_indices) for x in datasets); support_points=sum(len(x.gp_training_indices) for x in datasets)
    print(f"[PIPELINE] complete measurement/NF grid={measurement_points}; calibration/GP support={support_points}",flush=True)
    print(f"[PIPELINE 2/6] positive full-VEVP calibration; seed={args.calibration_seed}",flush=True)
    calibration,features=calibrate_and_build_f3(datasets,CalibrationConfig(starts=args.calibration_starts,max_nfev=args.calibration_max_nfev,seed=args.calibration_seed,verbose=True))
    feature_manifest=export_calibrated_features(calibration,features,args.output_dir/"02_calibration_f3")
    print(f"[PIPELINE 3/6] F3 ready; objective={calibration.objective:.8g}, success={calibration.success}",flush=True)
    if args.require_calibration_success and not calibration.success:
        raise RuntimeError(
            "Production calibration gate failed: the full-positive VEVP optimizer "
            f"did not converge (objective={calibration.objective:.8g}, nfev={calibration.nfev}, "
            f"message={calibration.message!r})"
        )
    print(f"[PIPELINE 4/6] fitting nine exact MLL ARD-RBF GPs; seed={args.gp_seed}",flush=True)
    sampler=fit_nine_f3_gps(datasets,features,config=ExactGPConfig(iterations=args.gp_iterations,starts=args.gp_starts,seed=args.gp_seed,device=args.device,dtype=args.dtype),posterior_kind="latent")
    if sampler.contract["mode"]!="online_gp" or sampler.contract["stored_response_bank"]: raise RuntimeError(f"Online-GP contract violated: {sampler.contract}")
    first=sampler.draw(samples=2,iteration=0); second=sampler.draw(samples=2,iteration=1); fresh=not np.array_equal(first,second)
    if first.shape[1]!=measurement_points or not fresh: raise RuntimeError("GP full-grid/fresh-draw check failed")
    gp_check={"contract":sampler.contract,"draw_shape":list(first.shape),"fresh_iteration_draws_differ":fresh,"maximum_absolute_draw_difference":float(np.max(np.abs(first-second)))}
    (args.output_dir/"online_gp_check.json").write_text(json.dumps(gp_check,indent=2)+"\n",encoding="utf-8"); print(f"[PIPELINE] online latent GP check passed: {gp_check}",flush=True)
    print(f"[PIPELINE 5/6] differentiable full-grid evaluator ({args.device}, {args.dtype})",flush=True)
    custom_parameters=_candidate_parameters(args)
    evaluator=ReducedVEVPEvaluator(datasets,candidate_class=args.candidate_class,parameter_names=custom_parameters,device=args.device,dtype=args.dtype)
    if sum(evaluator.curve_sizes)!=measurement_points: raise RuntimeError("Evaluator/query-grid mismatch")
    if args.cuda_compile: print("[PIPELINE] enabling strict TorchInductor curve-history kernels",flush=True); evaluator.enable_strict_cuda_compile()
    calibrated=dict(zip(calibration.parameter_names,calibration.parameters,strict=True))
    reduced_calibration=np.asarray([calibrated[name] for name in evaluator.parameter_names])
    gradient_check=_finite_gradient_check(evaluator,reduced_calibration,args.device,args.dtype,args.function_samples)
    compile_check={"requested":bool(args.cuda_compile),"active":bool(getattr(evaluator,"compile_active",False)),"compiled_graphs":int(getattr(evaluator,"compile_count",0)),"backend":"torchinductor_triton","cuda_graph_capture":False}
    if args.cuda_compile and not compile_check["active"]: raise RuntimeError("CUDA compilation was required but no TorchInductor graph was compiled")
    print(f"[PIPELINE] finite-gradient check passed: {gradient_check}",flush=True); print(f"[PIPELINE] strict compile check passed: {compile_check}",flush=True)
    config=DistillationConfig(iterations=args.iterations,function_samples=args.function_samples,flow_layers=args.flow_layers,reciprocal_parameters=args.reciprocal_parameters,learning_rate_flow=args.flow_learning_rate,learning_rate_critic=args.critic_learning_rate,flow_lr_decay=args.flow_learning_rate_decay,pointwise_normalization=args.pointwise_normalization,normalization_samples=args.normalization_samples,checkpoint_parameter_samples=args.checkpoint_parameter_samples,checkpoint_interval=args.checkpoint_interval,print_interval=args.print_interval,seed=args.nf_seed,device=args.device,dtype=args.dtype)
    print(f"[PIPELINE 6/6] online-GP multi-critic NF; RMSprop flow, AdamW critics; iterations={args.iterations}, seed={args.nf_seed}",flush=True); dist=args.output_dir/"03_distillation"
    if args.smoke_resume_split:
        first_config=replace(config,iterations=args.smoke_resume_split,checkpoint_interval=args.smoke_resume_split); train_distillation(target_sampler=sampler,evaluator=evaluator,output_dir=dist,config=first_config)
        resume=dist/"checkpoints"/f"iteration_{args.smoke_resume_split:08d}"; print(f"[PIPELINE] exercising resume from {resume}",flush=True); train_distillation(target_sampler=sampler,evaluator=evaluator,output_dir=dist,config=config,resume_from=resume)
    else: train_distillation(target_sampler=sampler,evaluator=evaluator,output_dir=dist,config=config,resume_from=args.resume_from)
    final_checkpoint=dist/"checkpoints"/f"iteration_{args.iterations:08d}"
    marginal_plots=plot_parameter_marginals(final_checkpoint,truth=truth,parameter_names=evaluator.parameter_names)
    print(f"[PIPELINE] final parameter-marginal plots: {', '.join(str(path) for path in marginal_plots)}",flush=True)
    metrics_path,_response_metrics=_final_response_diagnostics(sampler=sampler,evaluator=evaluator,datasets=datasets,checkpoint=final_checkpoint,output_dir=dist,batch_size=args.function_samples)
    print(f"[PIPELINE] final complete-grid response diagnostics: {metrics_path}",flush=True)
    maxwell_path=_maxwell_diagnostics(final_checkpoint,evaluator.parameter_names,truth,dist)
    if maxwell_path: print(f"[PIPELINE] Maxwell fingerprint diagnostics: {maxwell_path}",flush=True)
    effective={"truth_class":args.truth_class,"gp_observation_fraction":training_fraction,"calibration":{"starts":args.calibration_starts,"max_nfev":args.calibration_max_nfev,"require_success":args.require_calibration_success},"gp":{"starts":args.gp_starts,"iterations":args.gp_iterations,"posterior":"latent","sampling":"online_fresh_each_iteration"},"distillation":{"iterations":args.iterations,"function_samples":args.function_samples,"flow_layers":args.flow_layers,"reciprocal_parameters":args.reciprocal_parameters,"flow_learning_rate":args.flow_learning_rate,"flow_learning_rate_decay":args.flow_learning_rate_decay,"critic_learning_rate":args.critic_learning_rate,"pointwise_normalization":args.pointwise_normalization,"normalization_samples":args.normalization_samples,"checkpoint_parameter_samples":args.checkpoint_parameter_samples,"checkpoint_interval":args.checkpoint_interval,"print_interval":args.print_interval},"runtime":{"device":args.device,"dtype":args.dtype,"cuda_compile":args.cuda_compile}}
    manifest={"status":"complete","truth_class":args.truth_class,"candidate_class":evaluator.candidate_class,"candidate_parameter_names":list(evaluator.parameter_names),"truth":truth,"configuration":{"production_source":str(args.config.resolve()) if args.config else None,"production_values":args.production_config,"measurement_grid_source":measurement_cfg["_source"],"measurement_grid_values":measurement_cfg,"effective":effective},"seeds":{"observation_root":args.observation_seed,"calibration":args.calibration_seed,"gp":args.gp_seed,"nf":args.nf_seed},"seed_derivation":{"observation_curve_streams":"SeedSequence(observation_root).spawn(9)","gp_optimization":"curve r uses gp_seed + 100003*r; start s adds 1009*s","gp_iteration_draw":"curve r at iteration k uses gp_seed + k + r","nf":"nf_seed controls initialization and checkpointed Torch RNG state"},"observation_noise_streams":"SeedSequence.spawn: one generator per curve","measurement_manifest":str(measurement_manifest),"feature_manifest":str(feature_manifest),"response_metrics":str(metrics_path),"maxwell_fingerprint":str(maxwell_path) if maxwell_path else None,"grid":{"integration_points":sum(len(x.integration_time) for x in datasets),"measurement_and_nf_points":measurement_points,"gp_and_calibration_points":support_points},"online_gp_check":gp_check,"gradient_check":gradient_check,"compile_check":compile_check,"optimizers":{"flow":"RMSprop","critics":"AdamW","critic_betas":[0.0,0.9]},"device":args.device,"dtype":args.dtype,"cuda_compile":args.cuda_compile,"runtime_versions":_runtime_versions(),"checkpoint_resume_exercised":bool(args.smoke_resume_split or args.resume_from)}
    (args.output_dir/"run_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(f"[PIPELINE COMPLETE] {args.output_dir/'run_manifest.json'}",flush=True)

if __name__=="__main__": main()
