"""Minimal typed contracts for reproducible study configuration.

These types intentionally encode only facts already verified in the production
artifacts. They contain no constitutive or inference implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ModelClass(str, Enum):
    E = "E"
    VE = "VE"
    EVP = "EVP"
    VEEP = "VEEP"
    VEVP = "VEVP"
    VEVP_NO_ETA = "VEVP_NO_ETA"


class PosteriorKind(str, Enum):
    LATENT = "latent"
    PREDICTIVE = "predictive"


class SamplingMode(str, Enum):
    ONLINE_GP = "online_gp"
    FIXED_BANK = "fixed_bank"


@dataclass(frozen=True)
class MeasurementGridConfig:
    """Canonical spline-driven measurement-grid selection policy."""

    smoothing_factor: float = 1.1
    moving_average_window: int = 3
    score_scale_quantile: float = 0.95
    low_zone_quantile: float = 0.60
    high_zone_quantile: float = 0.85
    score_weight: float = 0.20
    duration_power: float = 1.0
    low_zone_relative_duration: bool = True
    high_zone_score_bias_power: float = 2.0
    high_zone_score_bias_floor: float = 0.05
    high_tolerance: float = 0.005
    fixed_point_budget: bool = False

    def __post_init__(self) -> None:
        if self.smoothing_factor <= 0.0 or self.moving_average_window < 1:
            raise ValueError("Spline and score smoothing settings must be positive")
        if not 0 < self.score_scale_quantile <= 1:
            raise ValueError("Score scale quantile must lie in (0,1]")
        if not 0 <= self.low_zone_quantile <= self.high_zone_quantile <= 1:
            raise ValueError("Zone quantiles are invalid")
        if self.duration_power <= 0 or self.high_tolerance <= 0:
            raise ValueError("Allocation and interpolation settings must be positive")
        if self.fixed_point_budget:
            raise ValueError("The paper method uses adaptive allocation, not a fixed point budget")


@dataclass(frozen=True)
class CoordinatePartitionPolicy:
    """Study-level split applied after each measurement grid is realized."""

    gp_observation_fraction: float = 0.70
    posterior_query_fraction: float = 1.0
    nf_query_fraction: float = 1.0
    preserve_curve_endpoints: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.gp_observation_fraction < 1.0:
            raise ValueError("GP observation fraction must lie strictly between zero and one")
        if self.posterior_query_fraction != 1.0 or self.nf_query_fraction != 1.0:
            raise ValueError("GP posterior and NF must use the complete selected measurement grid")
        if not self.preserve_curve_endpoints:
            raise ValueError("Every curve endpoint must remain in GP observations")


@dataclass(frozen=True)
class CoordinatePartition:
    """Relationship between measurement, GP-observation, and NF query grids."""

    measurement_points: int
    gp_observation_points: int
    nf_query_points: int

    def __post_init__(self) -> None:
        if self.measurement_points < 1:
            raise ValueError("measurement_points must be positive")
        if not 1 <= self.gp_observation_points <= self.measurement_points:
            raise ValueError("gp_observation_points must lie in the measurement grid")
        if self.nf_query_points != self.measurement_points:
            raise ValueError("NF queries must cover the complete selected measurement grid")

    @property
    def gp_observation_fraction(self) -> float:
        return self.gp_observation_points / self.measurement_points


@dataclass(frozen=True)
class SeedBundle:
    root: int
    observation_noise: int
    gp_optimization: int
    nf: int
    calibration: int = 1729

    def __post_init__(self) -> None:
        seeds = (
            self.root,
            self.observation_noise,
            self.gp_optimization,
            self.nf,
            self.calibration,
        )
        if any(seed < 0 for seed in seeds):
            raise ValueError("Seeds must be non-negative")


@dataclass(frozen=True)
class GPConfig:
    posterior_kind: PosteriorKind = PosteriorKind.LATENT
    sampling_mode: SamplingMode = SamplingMode.ONLINE_GP
    independent_curves: int = 9
    dtype: str = "float64"

    def __post_init__(self) -> None:
        if self.independent_curves != 9:
            raise ValueError("The paper protocol requires nine independent curve GPs")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError(f"Unsupported dtype: {self.dtype}")


@dataclass(frozen=True)
class DistillationConfig:
    iterations: int = 20_000
    batch_size: int = 512
    critics: int = 9
    flow_layers: int = 4
    flow_optimizer: str = "RMSprop"
    flow_learning_rate: float = 5.0e-4
    flow_learning_rate_decay: float = 0.9999
    critic_optimizer: str = "AdamW"
    critic_learning_rate: float = 1.0e-4
    critic_betas: tuple[float, float] = (0.0, 0.9)
    reciprocal_parameters: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.reciprocal_parameters, bool):
            raise ValueError("reciprocal_parameters must be a boolean")
        if min(self.iterations, self.batch_size, self.critics, self.flow_layers) < 1:
            raise ValueError("Distillation counts must be positive")
        if self.flow_optimizer != "RMSprop" or self.critic_optimizer != "AdamW":
            raise ValueError("Paper optimizer contract is RMSprop(flow) and AdamW(critics)")
        if min(self.flow_learning_rate, self.flow_learning_rate_decay, self.critic_learning_rate) <= 0:
            raise ValueError("Learning rates and decay must be positive")
        if self.critic_betas != (0.0, 0.9):
            raise ValueError("Paper AdamW critic betas are (0.0, 0.9)")


@dataclass(frozen=True)
class StudyConfig:
    name: str
    truth_class: ModelClass
    candidate_class: ModelClass
    partition_policy: CoordinatePartitionPolicy
    seeds: SeedBundle
    measurement_grid: MeasurementGridConfig = MeasurementGridConfig()
    gp: GPConfig = GPConfig()
    distillation: DistillationConfig = DistillationConfig()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Study name must not be empty")
