"""Load the paper YAML files into executable workflow configurations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..data import NoiseConfig, SplineSelectionConfig
from ..protocols import IntegrationGridConfig


def load_yaml(path: Path) -> dict[str, Any]:
    source = Path(path).resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration must be a mapping: {source}")
    payload["_source"] = str(source)
    return payload


def load_measurement_grid_config(path: Path):
    cfg = load_yaml(path)
    integration = cfg["integration_grid"]
    observations = cfg["observations"]
    smoothing = cfg["smoothing"]
    allocation = cfg["allocation"]
    partition = cfg["gp_partition"]
    required_contract = {
        "integration_grid.construction": (integration["construction"], "strain_event_aware_two_rate"),
        "integration_grid.retain_all_phase_boundaries": (integration["retain_all_phase_boundaries"], True),
        "smoothing.method": (smoothing["method"], "noise_weighted_cubic_smoothing_spline"),
        "smoothing.use_for_gradient_score": (smoothing["use_for_gradient_score"], True),
        "smoothing.use_for_adaptive_allocation": (smoothing["use_for_adaptive_allocation"], True),
        "allocation.fixed_point_budget": (allocation["fixed_point_budget"], False),
        "allocation.retain_zone_boundaries": (allocation["retain_zone_boundaries"], True),
        "gp_partition.strategy": (partition["strategy"], "deterministic_zone_stratified"),
        "gp_partition.preserve_curve_endpoints": (partition["preserve_curve_endpoints"], True),
        "gp_partition.posterior_query_fraction": (partition["posterior_query_fraction"], 1.0),
        "gp_partition.nf_query_fraction": (partition["nf_query_fraction"], 1.0),
    }
    for name, (actual, expected) in required_contract.items():
        if actual != expected:
            raise ValueError(f"Unsupported paper measurement-grid setting {name}={actual!r}; expected {expected!r}")
    grid = IntegrationGridConfig(
        history_intervals=int(integration["history_intervals"]),
        change_intervals=int(integration["characteristic_change_intervals"]),
        hold_factor=float(integration["hold_dt_factor"]),
        min_hold_intervals=int(integration["minimum_hold_intervals"]),
    )
    noise = NoiseConfig(
        relative_stddev=float(observations["relative_noise_stddev"]),
        floor_fraction_of_peak=float(observations["noise_floor_fraction_of_peak"]),
    )
    selection = SplineSelectionConfig(
        smoothing_factor=float(smoothing["smoothing_factor"]),
        moving_average_window=int(smoothing["gradient_change_moving_average_window"]),
        score_scale_quantile=float(smoothing["score_scale_quantile"]),
        low_zone_quantile=float(allocation["low_zone_quantile"]),
        high_zone_quantile=float(allocation["high_zone_quantile"]),
        score_weight=float(allocation["score_weight"]),
        duration_power=float(allocation["duration_power"]),
        low_zone_relative_duration=bool(allocation["low_zone_relative_duration"]),
        high_zone_score_bias_power=float(allocation["high_zone_score_bias_power"]),
        high_zone_score_bias_floor=float(allocation["high_zone_score_bias_floor"]),
        high_tolerance=float(allocation["high_zone_interpolation_tolerance"]),
    )
    return cfg, grid, noise, selection, float(partition["observation_fraction"])


def load_production_config(path: Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    if int(cfg.get("schema_version", -1)) != 1:
        raise ValueError("Production configuration requires schema_version: 1")
    gp, dist, runtime = cfg["gp"], cfg["distillation"], cfg["runtime"]
    if not isinstance(dist.get("reciprocal_parameters", False), bool):
        raise ValueError("distillation.reciprocal_parameters must be a boolean")
    fixed = {
        "calibration.candidate": (cfg["calibration"]["candidate"], "full_positive_VEVP"),
        "gp.curves": (gp["curves"], 9), "gp.mean": (gp["mean"], "zero"),
        "gp.kernel": (gp["kernel"], "ARD_RBF"), "gp.posterior": (gp["posterior"], "latent"),
        "gp.inference": (gp["inference"], "exact_marginal_likelihood_point_estimation"),
        "gp.sampling": (gp["sampling"], "online_fresh_each_iteration"),
        "distillation.critics": (dist["critics"], 9),
        "distillation.flow_optimizer": (dist["flow_optimizer"], "RMSprop"),
        "distillation.critic_optimizer": (dist["critic_optimizer"], "AdamW"),
        "distillation.critic_betas": (list(dist["critic_betas"]), [0.0, 0.9]),
        "distillation.curve_aggregation": (dist["curve_aggregation"], "equal"),
        "runtime.cuda_graph_capture": (runtime["cuda_graph_capture"], False),
    }
    for name, (actual, expected) in fixed.items():
        if actual != expected:
            raise ValueError(f"Unsupported production contract {name}={actual!r}; expected {expected!r}")
    source = Path(cfg["_source"])
    measurement = Path(cfg["measurement_grid"]["config"])
    cfg["_measurement_grid_source"] = str(
        measurement if measurement.is_absolute() else (source.parent / measurement).resolve()
    )
    return cfg
