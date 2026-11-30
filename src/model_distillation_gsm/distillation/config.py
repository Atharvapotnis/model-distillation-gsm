from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DistillationConfig:
    iterations: int = 20_000
    function_samples: int = 512
    flow_layers: int = 4
    flow_hidden_width_factor: float = 4.0
    critic_layers: int = 2
    critic_hidden_width_factor: float = 4.0
    critic_steps: int = 2
    gradient_penalty: float = 10.0
    learning_rate_flow: float = 5e-4
    learning_rate_critic: float = 1e-4
    flow_lr_decay: float = .9999
    critic_lr_decay: float = 1.0
    pointwise_normalization: bool = True
    normalization_samples: int = 32_768
    checkpoint_interval: int = 1_000
    checkpoint_parameter_samples: int = 8_192
    print_interval: int = 100
    seed: int = 1729
    device: str = "cuda"
    dtype: str = "float64"
    reciprocal_parameters: bool = False

    def __post_init__(self):
        if not isinstance(self.reciprocal_parameters, bool):
            raise ValueError("reciprocal_parameters must be a boolean")
        counts=(self.iterations,self.function_samples,self.flow_layers,self.critic_layers,self.critic_steps,self.normalization_samples,self.checkpoint_interval,self.checkpoint_parameter_samples)
        if min(counts)<1 or min(self.gradient_penalty,self.learning_rate_flow,self.learning_rate_critic,self.flow_lr_decay,self.critic_lr_decay)<=0: raise ValueError("Distillation counts and rates must be positive")
        if self.dtype not in {"float32","float64"}: raise ValueError("dtype must be float32 or float64")
