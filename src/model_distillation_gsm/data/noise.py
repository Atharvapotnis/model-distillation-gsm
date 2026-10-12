"""Reproducible heteroscedastic observation noise used by the GP stage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NoiseConfig:
    relative_stddev: float = 0.05
    floor_fraction_of_peak: float = 0.01
    minimum_absolute_stddev: float = 0.0

    def __post_init__(self) -> None:
        if min(self.relative_stddev, self.floor_fraction_of_peak, self.minimum_absolute_stddev) < 0:
            raise ValueError("Noise scales cannot be negative")


def noise_standard_deviation(clean: np.ndarray, config: NoiseConfig = NoiseConfig()) -> np.ndarray:
    """Return ``max(relative*abs(y), floor*peak, absolute_floor)`` per channel."""
    values = np.asarray(clean, dtype=float)
    matrix = values[:, None] if values.ndim == 1 else values
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("clean response must be a nonempty vector or point-by-channel matrix")
    peak = np.maximum(np.max(np.abs(matrix), axis=0, keepdims=True), 1e-12)
    floor = np.maximum(config.floor_fraction_of_peak * peak, config.minimum_absolute_stddev)
    result = np.maximum(config.relative_stddev * np.abs(matrix), floor)
    return result[:, 0] if values.ndim == 1 else result


def spawn_observation_streams(root_seed: int, count: int) -> tuple[np.random.Generator, ...]:
    """Create reproducible, non-overlapping per-curve random streams.

    The root seed is expanded by :class:`numpy.random.SeedSequence`; each
    spawned child initializes exactly one generator.  Downstream code receives
    the generator itself, so it cannot accidentally reset several curves to a
    shared integer seed.
    """
    if count < 1:
        raise ValueError("count must be positive")
    children = np.random.SeedSequence(int(root_seed)).spawn(int(count))
    return tuple(np.random.default_rng(child) for child in children)


def sample_observations(
    clean: np.ndarray,
    *,
    rng: np.random.Generator,
    config: NoiseConfig = NoiseConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Draw observations from an explicitly supplied random stream."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator from a spawned observation stream")
    stddev = noise_standard_deviation(clean, config)
    return np.asarray(clean, float) + rng.normal(scale=stddev, size=np.asarray(clean).shape), stddev
