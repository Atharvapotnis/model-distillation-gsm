"""Zero-mean exact ARD-RBF GP with marginal-likelihood point estimation."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExactGPConfig:
    iterations: int = 250
    learning_rate: float = .08
    starts: int = 5
    seed: int = 1729
    device: str = "cpu"
    dtype: str = "float64"

    def __post_init__(self) -> None:
        if min(self.iterations, self.starts) < 1 or self.learning_rate <= 0 or self.seed < 0:
            raise ValueError("Invalid GP optimization configuration")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")


@dataclass
class FittedF3GP:
    model: object
    likelihood: object
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_scale: float
    metadata: dict[str, object]
    device: object
    dtype: object

    def _features(self, raw: np.ndarray):
        import torch
        standardized = (np.asarray(raw, float)-self.feature_mean)/self.feature_scale
        return torch.as_tensor(standardized, dtype=self.dtype, device=self.device)

    def latent_distribution(self, features: np.ndarray):
        import gpytorch, torch
        self.model.eval(); self.likelihood.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var(), gpytorch.settings.cholesky_jitter(1e-4 if self.dtype == torch.float32 else 1e-7):
            return self.model(self._features(features))

    def latent_moments(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        distribution = self.latent_distribution(features)
        return distribution.mean.detach().cpu().numpy()*self.target_scale, distribution.variance.clamp_min(0).sqrt().detach().cpu().numpy()*self.target_scale

    def predictive_moments(self, features: np.ndarray, observation_noise_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, latent_std = self.latent_moments(features)
        noise = np.asarray(observation_noise_std, float).reshape(-1)
        if noise.shape != mean.shape: raise ValueError("Query noise must match query coordinates")
        return mean, np.sqrt(latent_std**2+noise**2)

    def sample_latent_torch(self, features: np.ndarray, *, samples: int, seed: int):
        import gpytorch, torch
        if samples < 1: raise ValueError("samples must be positive")
        x = self._features(features); devices = [x.device] if x.is_cuda else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(int(seed));
            if x.is_cuda: torch.cuda.manual_seed_all(int(seed))
            with gpytorch.settings.fast_pred_var(), gpytorch.settings.linalg_dtypes(default=self.dtype), gpytorch.settings.cholesky_jitter(1e-4 if self.dtype == torch.float32 else 1e-7):
                distribution = self.model(x)
                if self.dtype == torch.float32: distribution = distribution.add_jitter(1e-4)
                return distribution.rsample(torch.Size((samples,)))*self.target_scale

    def sample_latent(self, features: np.ndarray, *, samples: int, seed: int) -> np.ndarray:
        return self.sample_latent_torch(features, samples=samples, seed=seed).detach().cpu().numpy()

    def sample_predictive(self, features: np.ndarray, observation_noise_std: np.ndarray, *, samples: int, seed: int) -> np.ndarray:
        return self.sample_predictive_torch(features,observation_noise_std,samples=samples,seed=seed).detach().cpu().numpy()

    def sample_predictive_torch(self, features: np.ndarray, observation_noise_std: np.ndarray, *, samples: int, seed: int):
        import torch
        latent = self.sample_latent_torch(features, samples=samples, seed=seed)
        noise = torch.as_tensor(np.asarray(observation_noise_std, float), dtype=self.dtype, device=self.device)
        if noise.numel() != latent.shape[-1]: raise ValueError("Query noise must match query coordinates")
        devices = [latent.device] if latent.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            noise_seed = (int(seed)+2_147_483_647)%(2**63-1); torch.manual_seed(noise_seed)
            if latent.is_cuda: torch.cuda.manual_seed_all(noise_seed)
            return latent+torch.randn_like(latent)*noise


def fit_exact_f3_gp(features: np.ndarray, targets: np.ndarray, noise_std: np.ndarray, config: ExactGPConfig = ExactGPConfig()) -> FittedF3GP:
    """Fit one independent GP by exact marginal likelihood."""
    import gpytorch, torch
    x, y, noise = np.asarray(features,float), np.asarray(targets,float).reshape(-1), np.asarray(noise_std,float).reshape(-1)
    if x.ndim != 2 or len(x) != len(y) or len(y) != len(noise) or len(y) < 2: raise ValueError("Misaligned or insufficient GP training arrays")
    device = torch.device("cuda" if config.device == "auto" and torch.cuda.is_available() else ("cpu" if config.device == "auto" else config.device))
    dtype = torch.float32 if config.dtype == "float32" else torch.float64
    if device.type == "mps" and dtype == torch.float64: raise ValueError("MPS does not support float64")
    mean, scale = x.mean(0), np.maximum(x.std(0),1e-12); xs=(x-mean)/scale
    target_scale=max(float(y.std()),float(np.max(np.abs(y)))*1e-3,1e-10)
    tx=torch.as_tensor(xs,dtype=dtype,device=device); ty=torch.as_tensor(y/target_scale,dtype=dtype,device=device)
    tn=torch.as_tensor(np.maximum(noise/target_scale,1e-7)**2,dtype=dtype,device=device)
    dimensions=x.shape[1]
    class ExactARDGP(gpytorch.models.ExactGP):
        def __init__(self, train_x, train_y, likelihood):
            super().__init__(train_x,train_y,likelihood); self.mean_module=gpytorch.means.ZeroMean(); self.covar_module=gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=dimensions))
        def forward(self,z): return gpytorch.distributions.MultivariateNormal(self.mean_module(z),self.covar_module(z))
    best=None
    for start in range(config.starts):
        torch.manual_seed(config.seed+1009*start)
        likelihood=gpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=tn,learn_additional_noise=False).to(device=device,dtype=dtype)
        model=ExactARDGP(tx,ty,likelihood).to(device=device,dtype=dtype)
        model.covar_module.base_kernel.lengthscale=torch.full((1,dimensions),.35*1.7**start,dtype=dtype,device=device)
        model.covar_module.outputscale=1.0
        optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate); mll=gpytorch.mlls.ExactMarginalLogLikelihood(likelihood,model)
        model.train(); likelihood.train()
        for _ in range(config.iterations):
            optimizer.zero_grad();
            with gpytorch.settings.cholesky_jitter(1e-7): loss=-mll(model(tx),ty)
            loss.backward(); optimizer.step()
        with torch.no_grad(), gpytorch.settings.cholesky_jitter(1e-7): score=float(mll(model(tx),ty).cpu())
        if best is None or score>best[0]: best=(score,start,copy.deepcopy(model.state_dict()))
    likelihood=gpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=tn,learn_additional_noise=False).to(device=device,dtype=dtype); model=ExactARDGP(tx,ty,likelihood).to(device=device,dtype=dtype); model.load_state_dict(best[2]); model.eval(); likelihood.eval()
    lengthscales=model.covar_module.base_kernel.lengthscale.detach().cpu().reshape(-1).numpy()
    metadata={"backend":"gpytorch_exact_mll_ard_rbf","inference":"marginal_likelihood_point_estimation","mean":"zero","likelihood":"fixed_heteroscedastic_noise","selected_start":int(best[1]),"exact_mll":float(best[0]),"outputscale_physical":float(model.covar_module.outputscale.detach().cpu())*target_scale**2,"ard_lengthscales_standardized":lengthscales.tolist(),"target_scale":target_scale,"device":str(device),"dtype":str(dtype)}
    return FittedF3GP(model,likelihood,mean,scale,target_scale,metadata,device,dtype)
