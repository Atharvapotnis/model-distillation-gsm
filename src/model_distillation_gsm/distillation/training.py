"""Multi-critic Wasserstein training with resumable checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import DistillationConfig
from .networks import build_critics, build_parameter_flow


OPTIMIZER_CONTRACT = {
    "flow": {"name": "RMSprop"},
    "critics": {"name": "AdamW", "betas": [0.0, 0.9]},
}


def _split(values, sizes):
    result=[]; start=0
    for size in sizes: result.append(values[:,start:start+size]); start+=size
    return result


def _gradient_penalty(critic, real, fake):
    import torch
    alpha=torch.rand((len(real),1),device=real.device,dtype=real.dtype); mixed=(alpha*real+(1-alpha)*fake).requires_grad_(True); score=critic(mixed)
    gradient=torch.autograd.grad(score,mixed,torch.ones_like(score),create_graph=True,retain_graph=True)[0]
    return torch.mean((torch.linalg.vector_norm(gradient,dim=1)-1)**2)


def _normalization(target_sampler, config, device, dtype):
    import torch
    draws=target_sampler.draw_torch(samples=config.normalization_samples,iteration=-1,device=device,dtype=dtype)
    mean=draws.mean(0); std=draws.std(0,unbiased=False); return mean,torch.clamp_min(std,1e-12)


def _save_checkpoint(path, *, iteration, flow, critics, flow_optimizer, critic_optimizer, flow_scheduler, critic_scheduler, history, config, parameter_samples):
    import torch
    path.mkdir(parents=True,exist_ok=True)
    torch.save({"iteration":iteration,"flow":flow.state_dict(),"critics":critics.state_dict(),"flow_optimizer":flow_optimizer.state_dict(),"critic_optimizer":critic_optimizer.state_dict(),"flow_scheduler":flow_scheduler.state_dict(),"critic_scheduler":critic_scheduler.state_dict(),"torch_rng_state":torch.get_rng_state(),"cuda_rng_state":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},path/"training_state.pt")
    np.savez_compressed(path/"parameter_samples.npz",samples=parameter_samples)
    summary={"iteration":iteration,"config":vars(config),"history":history,"optimizer_contract":OPTIMIZER_CONTRACT,"checkpoint_contract":"iteration-based resumable training state"}
    (path/"checkpoint.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


def train_distillation(*, target_sampler, evaluator, output_dir: Path, config: DistillationConfig = DistillationConfig(), resume_from: Path | None = None):
    """Distill fresh GP paths into a positive parameter distribution."""
    import torch
    device=torch.device(config.device); dtype=torch.float32 if config.dtype=="float32" else torch.float64; torch.manual_seed(config.seed)
    if device.type=="cuda": torch.cuda.manual_seed_all(config.seed)
    parameter_names=tuple(evaluator.parameter_names)
    signs=np.asarray([-1. if config.reciprocal_parameters and name in {"g_mw_0","sigma_y"} else 1. for name in parameter_names])
    flow=build_parameter_flow(dimension=len(parameter_names),layers=config.flow_layers,width_factor=config.flow_hidden_width_factor,latent_signs=signs,device=device,dtype=dtype)
    critics=build_critics(evaluator.curve_sizes,layers=config.critic_layers,width_factor=config.critic_hidden_width_factor,device=device,dtype=dtype)
    flow_optimizer=torch.optim.RMSprop(flow.parameters(),lr=config.learning_rate_flow)
    critic_optimizer=torch.optim.AdamW(critics.parameters(),lr=config.learning_rate_critic,betas=(0.0,0.9))
    flow_scheduler=torch.optim.lr_scheduler.ExponentialLR(flow_optimizer,gamma=config.flow_lr_decay)
    critic_scheduler=torch.optim.lr_scheduler.ExponentialLR(critic_optimizer,gamma=config.critic_lr_decay)
    mean,std=_normalization(target_sampler,config,device,dtype) if config.pointwise_normalization else (torch.zeros(sum(evaluator.curve_sizes),device=device,dtype=dtype),torch.ones(sum(evaluator.curve_sizes),device=device,dtype=dtype))
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True); history={"wasserstein":[],"critic_loss":[],"gradient_penalty":[],"curve_wasserstein":[]}; start_iteration=1
    if resume_from is not None:
        checkpoint_dir=Path(resume_from); payload=torch.load(checkpoint_dir/"training_state.pt",map_location=device); summary=json.loads((checkpoint_dir/"checkpoint.json").read_text(encoding="utf-8"))
        if summary.get("optimizer_contract") != OPTIMIZER_CONTRACT:
            raise RuntimeError("Cannot resume checkpoint: optimizer contract is not RMSprop(flow)/AdamW(critics)")
        # Check before loading: the saved signs buffer would overwrite the requested map.
        if summary["config"].get("reciprocal_parameters", True) != config.reciprocal_parameters:
            raise RuntimeError("Cannot resume checkpoint with a different reciprocal_parameters setting; start a new run")
        flow.load_state_dict(payload["flow"]); critics.load_state_dict(payload["critics"]); flow_optimizer.load_state_dict(payload["flow_optimizer"]); critic_optimizer.load_state_dict(payload["critic_optimizer"]); flow_scheduler.load_state_dict(payload["flow_scheduler"]); critic_scheduler.load_state_dict(payload["critic_scheduler"]); history={key:list(value) for key,value in summary["history"].items()}; start_iteration=int(payload["iteration"])+1; torch.set_rng_state(payload["torch_rng_state"].cpu());
        if device.type=="cuda" and payload.get("cuda_rng_state") is not None:
            # ``map_location=device`` also moves serialized RNG byte tensors.
            # CUDA generators require their state arguments to remain CPU
            # ByteTensors, so normalize them explicitly before restoration.
            cuda_rng_state=[state.detach().cpu() for state in payload["cuda_rng_state"]]
            torch.cuda.set_rng_state_all(cuda_rng_state)
        print(f"[NF] resumed from {checkpoint_dir} at iteration {start_iteration}",flush=True)
    for iteration in range(start_iteration,config.iterations+1):
        critic_value=penalty_value=0.; curve_values=[]
        for critic_step in range(config.critic_steps):
            real=target_sampler.draw_torch(samples=config.function_samples,iteration=iteration*10_000+critic_step,device=device,dtype=dtype); fake=evaluator(flow.sample(config.function_samples)).detach(); real_blocks=_split((real-mean)/std,evaluator.curve_sizes); fake_blocks=_split((fake-mean)/std,evaluator.curve_sizes)
            critic_optimizer.zero_grad(set_to_none=True); objectives=[]; penalties=[]
            for critic,rb,fb in zip(critics,real_blocks,fake_blocks,strict=True): objectives.append(critic(rb).mean()-critic(fb).mean()); penalties.append(_gradient_penalty(critic,rb,fb))
            objective=torch.stack(objectives).mean(); penalty=torch.stack(penalties).mean(); loss=-objective+config.gradient_penalty*penalty; loss.backward(); torch.nn.utils.clip_grad_norm_(critics.parameters(),10.); critic_optimizer.step(); critic_value=float(loss.detach().cpu()); penalty_value=float(penalty.detach().cpu())
        for parameter in critics.parameters(): parameter.requires_grad_(False)
        real=target_sampler.draw_torch(samples=config.function_samples,iteration=iteration*10_000+9001,device=device,dtype=dtype); parameters=flow.sample(config.function_samples); fake=evaluator(parameters); real_blocks=_split((real-mean)/std,evaluator.curve_sizes); fake_blocks=_split((fake-mean)/std,evaluator.curve_sizes)
        flow_optimizer.zero_grad(set_to_none=True); curve_objectives=torch.stack([critic(rb).mean()-critic(fb).mean() for critic,rb,fb in zip(critics,real_blocks,fake_blocks,strict=True)]); generator_loss=curve_objectives.mean(); generator_loss.backward(); torch.nn.utils.clip_grad_norm_(flow.parameters(),1.); flow_optimizer.step(); flow_scheduler.step(); critic_scheduler.step()
        for parameter in critics.parameters(): parameter.requires_grad_(True)
        history["wasserstein"].append(float(generator_loss.detach().cpu())); history["critic_loss"].append(critic_value); history["gradient_penalty"].append(penalty_value); history["curve_wasserstein"].append(curve_objectives.detach().cpu().tolist())
        if iteration%config.print_interval==0 or iteration==1: print(f"[NF] iteration={iteration}/{config.iterations} W={history['wasserstein'][-1]:.6g} critic={critic_value:.6g} gp={penalty_value:.6g}",flush=True)
        if iteration%config.checkpoint_interval==0 or iteration==config.iterations:
            with torch.no_grad(): samples=flow.sample(config.checkpoint_parameter_samples).detach().cpu().numpy()
            _save_checkpoint(output_dir/"checkpoints"/f"iteration_{iteration:08d}",iteration=iteration,flow=flow,critics=critics,flow_optimizer=flow_optimizer,critic_optimizer=critic_optimizer,flow_scheduler=flow_scheduler,critic_scheduler=critic_scheduler,history=history,config=config,parameter_samples=samples)
    manifest={"completed_iterations":config.iterations,"resumed_from":str(resume_from) if resume_from is not None else None,"target_sampling_contract":target_sampler.contract,"parameter_names":list(parameter_names),"curve_sizes":list(evaluator.curve_sizes),"reciprocal_parameters":config.reciprocal_parameters,"normalization":"pointwise_std" if config.pointwise_normalization else "none","curve_aggregation":"equal_multi_critic","optimizer_contract":OPTIMIZER_CONTRACT,"checkpoint_interval":config.checkpoint_interval}
    (output_dir/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return flow,critics,history
