"""Fit and retain the nine independent F3 Gaussian processes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..gp import ExactGPConfig, OnlineGPSampler, fit_exact_f3_gp
from .calibrated_features import CurveFeatures
from .measurement_dataset import CurveDataset


def fit_nine_f3_gps(
    datasets: tuple[CurveDataset, ...], features: tuple[CurveFeatures, ...], *,
    config: ExactGPConfig = ExactGPConfig(), posterior_kind: str = "latent",
) -> OnlineGPSampler:
    """Condition on 70% coordinates and retain models for 100%-grid draws."""
    if len(datasets)!=9 or len(features)!=9: raise ValueError("The paper protocol requires exactly nine curves")
    models=[]; queries=[]; query_noise=[]
    for index,(data,curve) in enumerate(zip(datasets,features,strict=True)):
        if data.key!=curve.key: raise ValueError("Dataset/F3 curve order mismatch")
        source_train=data.gp_training_indices
        local=curve.gp_training_local_indices
        np.testing.assert_array_equal(curve.measurement_indices[local],source_train)
        model=fit_exact_f3_gp(curve.features[local],data.noisy_response[source_train],data.noise_stddev[source_train],replace(config,seed=config.seed+100_003*index))
        models.append(model); queries.append(curve.features); query_noise.append(data.noise_stddev[data.measurement_indices])
    return OnlineGPSampler(tuple(models),tuple(queries),config.seed,posterior_kind,tuple(query_noise))
