"""Autograd-compatible batched incompressible VEVP response evaluator."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np


def _configure_triton_libcuda_lookup():
    """Teach the container's older Triton about Singularity's driver link."""
    driver_dir=os.environ.get("TRITON_LIBCUDA_PATH","").strip()
    if not driver_dir or not Path(driver_dir,"libcuda.so").exists(): return
    try:
        import triton.common as triton_common
        import triton.common.build as triton_build
    except ImportError:
        return
    def resolved_libcuda_dirs(): return [driver_dir]
    triton_build.libcuda_dirs=resolved_libcuda_dirs; triton_common.libcuda_dirs=resolved_libcuda_dirs


def _solve_batched_group(time, strain_values, parameters, mode_code: int):
    """Solve a padded same-mode curve group in one compiled graph."""
    import torch
    tests,batch=time.shape[0],parameters.shape[0]
    G=parameters[:,0][None,:]; Gmw=parameters[:,1][None,:]; tau=parameters[:,2][None,:]; sy=parameters[:,3][None,:]
    hiso=parameters[:,4][None,:]; hkin=parameters[:,5][None,:]; eta=parameters[:,6][None,:]
    eye=torch.eye(3,device=parameters.device,dtype=parameters.dtype)[None,None,:,:]
    amw=torch.zeros((tests,batch,3,3),device=parameters.device,dtype=parameters.dtype); ai=torch.zeros_like(amw); aii=torch.zeros((tests,batch),device=parameters.device,dtype=parameters.dtype); aiii=torch.zeros_like(amw); curves=[]
    for step in range(time.shape[1]):
        v=strain_values[:,step]; diagonal=torch.stack((v,-v,v*0),dim=-1) if mode_code==1 else torch.stack((v,-v/2,-v/2),dim=-1)
        strain=torch.diag_embed(diagonal)[:,None,:,:]; dt=time.new_zeros((tests,)) if step==0 else time[:,step]-time[:,step-1]
        ratio=dt[:,None]/tau; e=strain-ai; amw_new=(amw+ratio[:,:,None,None]*e)/(1+ratio[:,:,None,None]); scale=1/(1+ratio); gbar=G+Gmw*scale
        trial=2*gbar[:,:,None,None]*e-2*(Gmw*scale)[:,:,None,None]*amw; shifted=trial-hkin[:,:,None,None]*aiii; norm=torch.linalg.vector_norm(shifted,dim=(2,3)); yield_value=torch.sqrt(parameters.new_tensor(1.5))*norm-sy-hiso*aii
        safe_dt=torch.clamp(dt[:,None],min=torch.finfo(parameters.dtype).eps); denominator=torch.sqrt(parameters.new_tensor(2/3))*(eta/safe_dt+hiso)+torch.sqrt(parameters.new_tensor(1.5))*(2*gbar+hkin); dg=torch.where((yield_value>0)&(dt[:,None]>0),yield_value/denominator,torch.zeros_like(yield_value)); direction=shifted/torch.clamp(norm[:,:,None,None],min=torch.finfo(parameters.dtype).eps); delta=dg[:,:,None,None]*direction
        ai=ai+delta; aii=aii+torch.sqrt(parameters.new_tensor(2/3))*dg; aiii=aiii+delta; amw=amw_new-(ratio/(1+ratio))[:,:,None,None]*delta; dev=trial-2*gbar[:,:,None,None]*delta; pressure=dev[:,:,2,2] if mode_code==1 else dev[:,:,1,1]; stress=dev-pressure[:,:,None,None]*eye; curves.append(stress[:,:,0,0]-stress[:,:,1,1] if mode_code==1 else stress[:,:,0,0])
    return torch.stack(curves,dim=2)


class BatchedVEVPEvaluator:
    parameter_names=("G","G_mw_0","g_mw_0","sigma_y","H_iso","H_kin","eta_p")

    def __init__(self, datasets, *, device, dtype):
        import torch
        self.datasets=tuple(datasets); self.device=torch.device(device); self.dtype=dtype
        self.curve_sizes=tuple(len(x.measurement_indices) for x in self.datasets)
        self._group_solver=_solve_batched_group; self.compile_count=0
        groups=[]
        for mode_code in (1,0):
            members=tuple(x for x in self.datasets if (x.key in {"T1","T2","T4"})==(mode_code==1))
            if not members:
                continue
            maximum=max(len(x.integration_time) for x in members); times=[]; strains=[]
            for data in members:
                padding=maximum-len(data.integration_time)
                times.append(np.pad(data.integration_time,(0,padding),constant_values=data.integration_time[-1]))
                strains.append(np.pad(data.integration_strain,(0,padding),constant_values=data.integration_strain[-1]))
            groups.append((mode_code,members,np.stack(times),np.stack(strains)))
        self._groups=tuple(groups)

    def enable_strict_cuda_compile(self):
        import torch
        if self.device.type!="cuda": raise ValueError("Strict compilation requires a CUDA evaluator")
        _configure_triton_libcuda_lookup()
        def backend(graph_module,example_inputs):
            self.compile_count+=1
            # Preserve Inductor/Triton kernel compilation while disabling
            # CUDA Graph capture. Graph replay previously corrupted the NF
            # backward pass after independent sensitivity evaluation.
            return torch._inductor.compile(
                graph_module,example_inputs,options={"triton.cudagraphs":False}
            )
        self._group_solver=torch.compile(_solve_batched_group,dynamic=False,fullgraph=True,backend=backend)

    @property
    def compile_active(self): return self.compile_count>0

    def __call__(self, parameters):
        import torch
        if parameters.ndim!=2 or parameters.shape[1]!=7: raise ValueError("Expected [batch,7] VEVP parameters")
        by_key={}
        for mode_code,members,time_values,strain_values in self._groups:
            times=torch.as_tensor(time_values,device=parameters.device,dtype=parameters.dtype); strains=torch.as_tensor(strain_values,device=parameters.device,dtype=parameters.dtype)
            histories=self._group_solver(times,strains,parameters,mode_code)
            for index,data in enumerate(members):
                query=torch.as_tensor(data.measurement_indices,device=parameters.device,dtype=torch.long); by_key[data.key]=histories[index].index_select(1,query)
        return torch.cat([by_key[data.key] for data in self.datasets],dim=1)


REDUCED_PARAMETER_FIELDS = {
    "E": ("G",),
    "VE": ("G", "G_mw_0", "g_mw_0"),
    "EVP": ("G", "sigma_y", "H_kin", "eta_p"),
    "VEEP": ("G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso"),
    "VEVP": BatchedVEVPEvaluator.parameter_names,
    "VEVP_NO_ETA": ("G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso", "H_kin"),
}


class ReducedVEVPEvaluator:
    """Embed a reduced candidate parameter vector in the full VEVP solver."""

    full_parameter_names = BatchedVEVPEvaluator.parameter_names
    inactive_defaults = {
        "G": 0.0,
        "G_mw_0": 0.0,
        "g_mw_0": 1.0,
        "sigma_y": 1.0e12,
        "H_iso": 0.0,
        "H_kin": 0.0,
        "eta_p": 0.0,
    }

    def __init__(self, datasets, *, candidate_class: str = "VEVP", parameter_names=None, device, dtype):
        import torch
        if parameter_names is None:
            label = candidate_class.strip().upper()
            if label not in REDUCED_PARAMETER_FIELDS:
                raise KeyError(f"Unknown candidate class {candidate_class!r}")
            resolved_names = REDUCED_PARAMETER_FIELDS[label]
        else:
            resolved_names = tuple(str(name).strip() for name in parameter_names)
            if not resolved_names:
                raise ValueError("A custom candidate must contain at least one parameter")
            unknown = set(resolved_names).difference(self.full_parameter_names)
            if unknown:
                raise ValueError(f"Unknown custom candidate parameters: {sorted(unknown)}")
            if len(set(resolved_names)) != len(resolved_names):
                raise ValueError("Custom candidate parameters must be unique")
            label = "CUSTOM"
        self.candidate_class = label
        self.parameter_names = resolved_names
        self._active_indices = tuple(self.full_parameter_names.index(name) for name in self.parameter_names)
        self._defaults = torch.as_tensor(
            [self.inactive_defaults[name] for name in self.full_parameter_names],
            device=device,
            dtype=torch.float32 if dtype == "float32" else torch.float64,
        )
        self.full = BatchedVEVPEvaluator(datasets, device=device, dtype=dtype)
        self.curve_sizes = self.full.curve_sizes

    def enable_strict_cuda_compile(self):
        self.full.enable_strict_cuda_compile()

    @property
    def compile_active(self):
        return self.full.compile_active

    @property
    def compile_count(self):
        return self.full.compile_count

    def __call__(self, parameters):
        if parameters.ndim != 2 or parameters.shape[1] != len(self.parameter_names):
            raise ValueError(f"Expected [batch,{len(self.parameter_names)}] reduced parameters")
        full = self._defaults[None, :].expand(len(parameters), -1).clone()
        full[:, self._active_indices] = parameters
        return self.full(full)
