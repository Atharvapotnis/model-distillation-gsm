"""Positive normalizing flow and one spectral-normalized critic per curve."""

from __future__ import annotations


def build_parameter_flow(*, dimension, layers, width_factor, latent_signs, device, dtype):
    import normflows as nf
    import torch
    import torch.nn as nn

    class SignedExponential(nn.Module):
        def __init__(self):
            super().__init__(); self.register_buffer("signs",torch.as_tensor(latent_signs,device=device,dtype=dtype))
        def forward(self,x):
            y=torch.exp(x*self.signs); return y,torch.sum(torch.log(y),dim=1)
        def inverse(self,y):
            x=torch.log(y)*self.signs; return x,torch.sum(torch.log(1/y),dim=1)
    transforms=[nf.flows.MaskedAffineAutoregressive(features=dimension,hidden_features=max(1,int(width_factor*dimension)),num_blocks=1,use_residual_blocks=False,random_mask=False,activation=torch.nn.functional.leaky_relu,dropout_probability=0,use_batch_norm=False) for _ in range(layers)]+[SignedExponential()]
    class Flow(nn.Module):
        def __init__(self):
            super().__init__(); self.transforms=nn.ModuleList(transforms); self.base=nf.distributions.base.DiagGaussian(dimension,trainable=False).to(device)
        def sample(self,n):
            x,_=self.base(n)
            for transform in self.transforms: x,_=transform(x)
            return x
    return Flow().to(device=device,dtype=dtype)


def build_critics(curve_sizes, *, layers, width_factor, device, dtype):
    import torch.nn as nn
    def one(size):
        width=max(1,int(width_factor*size)); modules=[]; previous=size
        for _ in range(layers):
            linear=nn.utils.parametrizations.spectral_norm(nn.Linear(previous,width)); nn.init.xavier_uniform_(linear.weight); nn.init.zeros_(linear.bias); modules.extend((linear,nn.Softplus())); previous=width
        output=nn.Linear(previous,1); nn.init.xavier_uniform_(output.weight); nn.init.zeros_(output.bias); modules.append(output); return nn.Sequential(*modules)
    return nn.ModuleList([one(size) for size in curve_sizes]).to(device=device,dtype=dtype)
