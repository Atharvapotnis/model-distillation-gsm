"""Mutually explicit online-GP and fixed-bank sampling contracts."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .exact_f3 import FittedF3GP


@dataclass
class OnlineGPSampler:
    models: tuple[FittedF3GP, ...]
    query_features: tuple[np.ndarray, ...]
    seed_base: int
    posterior_kind: str = "latent"
    query_noise_std: tuple[np.ndarray, ...] | None = None

    def __post_init__(self):
        if len(self.models)!=len(self.query_features): raise ValueError("Each curve needs one model and query grid")
        if self.posterior_kind not in {"latent","predictive"}: raise ValueError("posterior_kind must be latent or predictive")
        if self.posterior_kind=="predictive" and (self.query_noise_std is None or len(self.query_noise_std)!=len(self.models)): raise ValueError("Predictive sampling requires query noise for every curve")

    @property
    def contract(self):
        return {"mode":"online_gp","models_retained_in_memory":True,"stored_response_bank":False,"fresh_draws_each_iteration":True,"posterior_kind":self.posterior_kind,"observation_noise_included":self.posterior_kind=="predictive"}

    def draw(self, *, samples: int, iteration: int) -> np.ndarray:
        blocks=[]
        for index,(model,features) in enumerate(zip(self.models,self.query_features,strict=True)):
            seed=self.seed_base+int(iteration)+index
            block=model.sample_latent(features,samples=samples,seed=seed) if self.posterior_kind=="latent" else model.sample_predictive(features,self.query_noise_std[index],samples=samples,seed=seed)
            blocks.append(block)
        return np.concatenate(blocks,axis=1)

    def draw_torch(self, *, samples: int, iteration: int, device, dtype):
        import torch
        blocks=[]
        for index,(model,features) in enumerate(zip(self.models,self.query_features,strict=True)):
            seed=self.seed_base+int(iteration)+index
            block=model.sample_latent_torch(features,samples=samples,seed=seed) if self.posterior_kind=="latent" else model.sample_predictive_torch(features,self.query_noise_std[index],samples=samples,seed=seed)
            blocks.append(block.to(device=device,dtype=dtype))
        return torch.cat(blocks,dim=1)


@dataclass(frozen=True)
class FixedBankSampler:
    bank: np.ndarray
    seed_base: int

    def __post_init__(self):
        if np.asarray(self.bank).ndim!=2 or len(self.bank)<2: raise ValueError("bank must be a two-dimensional array with at least two paths")

    @property
    def contract(self): return {"mode":"fixed_bank","models_retained_in_memory":False,"stored_response_bank":True,"fresh_draws_each_iteration":False}

    def draw(self, *, samples: int, iteration: int) -> np.ndarray:
        rng=np.random.default_rng(self.seed_base+int(iteration)); indices=rng.integers(0,len(self.bank),size=int(samples)); return np.asarray(self.bank)[indices]

    def draw_torch(self, *, samples: int, iteration: int, device, dtype):
        import torch
        return torch.as_tensor(self.draw(samples=samples,iteration=iteration),device=device,dtype=dtype)


def build_fixed_bank(online: OnlineGPSampler, *, paths: int, seed: int) -> FixedBankSampler:
    if paths<2: raise ValueError("paths must be at least two")
    return FixedBankSampler(online.draw(samples=paths,iteration=0),seed)
