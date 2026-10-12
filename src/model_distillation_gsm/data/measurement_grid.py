"""Paper measurement-grid selection from a smoothed noisy stress history."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SplineSelectionConfig:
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

    def __post_init__(self) -> None:
        if self.smoothing_factor < 0 or self.moving_average_window < 1:
            raise ValueError("Smoothing settings are invalid")
        if not 0 < self.score_scale_quantile <= 1:
            raise ValueError("Score scale quantile is invalid")
        if not 0 <= self.low_zone_quantile <= self.high_zone_quantile <= 1:
            raise ValueError("Zone quantiles are invalid")
        if self.high_tolerance < 0 or self.duration_power <= 0:
            raise ValueError("Allocation settings are invalid")


@dataclass(frozen=True)
class MeasurementGridSelection:
    time: np.ndarray
    noisy_response: np.ndarray
    noise_stddev: np.ndarray
    spline_response: np.ndarray
    normalized_score: np.ndarray
    zone_labels: np.ndarray
    selected_indices: np.ndarray

    @property
    def selected_time(self) -> np.ndarray:
        return self.time[self.selected_indices]


def _fit_spline(time, response, noise, factor):
    if len(time) < 5:
        return response.copy()
    from scipy.interpolate import UnivariateSpline
    sigma = np.maximum(noise, 1e-12)
    return np.asarray(UnivariateSpline(time, response, w=1/sigma, s=factor*len(time), k=min(3, len(time)-1))(time), float)


def _score(time, smooth, config):
    slope = np.gradient(smooth, time)
    change = np.abs(np.gradient(slope, time))
    if config.moving_average_window > 1:
        change = np.convolve(change, np.ones(config.moving_average_window)/config.moving_average_window, mode="same")
    positive = change[change > 0]
    scale = np.quantile(positive, config.score_scale_quantile) if positive.size else 1.0
    return change/max(float(scale), 1e-12)


def _zones(score, config):
    positive = score[score > 0]
    if not positive.size:
        return np.full(len(score), "low", dtype="U6")
    low, high = np.quantile(positive, [config.low_zone_quantile, config.high_zone_quantile])
    return np.where(score >= high, "high", np.where(score >= low, "medium", "low"))


def _raw_spans(time, score, labels):
    result, start = [], 0
    for stop in range(1, len(labels)+1):
        if stop < len(labels) and labels[stop] == labels[start]:
            continue
        result.append({"zone": str(labels[start]), "start": start, "stop": stop-1,
                       "mean": float(np.mean(score[start:stop]))})
        start = stop
    return result


def _even(start, stop, count):
    available = np.arange(start, stop+1, dtype=int)
    if count >= len(available):
        return tuple(available.tolist())
    positions = np.unique(np.rint(np.linspace(0, len(available)-1, num=count)).astype(int))
    if positions[0] != 0:
        positions = np.insert(positions, 0, 0)
    if positions[-1] != len(available)-1:
        positions = np.append(positions, len(available)-1)
    return tuple(available[np.unique(positions)].tolist())


def _weighted(candidates, score, count, power, floor):
    if count <= 0 or not candidates:
        return tuple()
    if count >= len(candidates):
        return tuple(candidates)
    indices = np.asarray(candidates, dtype=int)
    values = score[indices]
    spread = float(np.ptp(values))
    if power <= 0 or spread <= 1e-15:
        positions = np.unique(np.rint(np.linspace(0, len(indices)-1, num=count)).astype(int))
        return tuple(indices[positions].tolist())
    normalized = np.clip((values-float(values.min()))/spread, 0, 1)
    weights = np.clip(floor, 0, 1)+(1-np.clip(floor, 0, 1))*normalized**power
    cumulative = np.cumsum(weights)
    targets = (np.arange(count, dtype=float)+0.5)*cumulative[-1]/count
    positions = np.unique(np.clip(np.searchsorted(cumulative, targets), 0, len(indices)-1))
    if len(positions) < count:
        used = set(positions.tolist())
        additions = [int(x) for x in np.argsort(-weights, kind="stable") if int(x) not in used]
        positions = np.concatenate((positions, additions[:count-len(positions)]))
    return tuple(indices[np.sort(positions[:count])].tolist())


def _allocate(time, score, labels, config):
    spans = _raw_spans(time, score, labels)
    total_duration = max(float(time[-1]-time[0]), 1e-12)
    max_mean = max(max(float(x["mean"]) for x in spans), 1e-12)
    low_durations = [float(time[x["stop"]]-time[x["start"]]) for x in spans if x["zone"] == "low"]
    max_low_duration = max(max(low_durations, default=0.0), 1e-12)
    base, strength = {"low":4, "medium":3, "high":4}, {"low":40, "medium":6, "high":10}
    selected = []
    for span in spans:
        zone, start, stop = span["zone"], span["start"], span["stop"]
        duration = max(0.0, float(time[stop]-time[start]))
        duration_measure = duration/max_low_duration if zone == "low" and config.low_zone_relative_duration else duration/total_duration
        extra = int(np.ceil(strength[zone]*(config.score_weight*float(span["mean"])/max_mean+(1-config.score_weight)*duration_measure**config.duration_power)))
        target = max(2, base[zone]+extra)
        if zone == "high" and config.high_zone_score_bias_power > 0:
            available = tuple(range(start, stop+1))
            local = available if target >= len(available) else tuple(sorted(set((start, stop)+_weighted(tuple(range(start+1, stop)), score, max(0,target-2), config.high_zone_score_bias_power, config.high_zone_score_bias_floor))))
        else:
            local = _even(start, stop, target)
        selected.extend(local)
    return spans, np.unique(np.asarray(selected, dtype=int))


def _refine_high(time, smooth, spans, selected_indices, tolerance):
    if tolerance <= 0:
        return selected_indices
    scale, selected = max(float(np.ptp(smooth)), 1e-12), set(selected_indices.tolist())
    for span in spans:
        if span["zone"] != "high" or span["stop"] <= span["start"]:
            continue
        start, stop = span["start"], span["stop"]
        candidates = np.arange(start, stop+1, dtype=int)
        selected.update((start, stop))
        while True:
            local = np.asarray(sorted(i for i in selected if start <= i <= stop), dtype=int)
            error = np.abs(smooth[candidates]-np.interp(time[candidates], time[local], smooth[local]))/scale
            error[np.isin(candidates, local)] = -np.inf
            worst = int(np.argmax(error))
            if not np.isfinite(error[worst]) or float(error[worst]) <= tolerance:
                break
            selected.add(int(candidates[worst]))
    return np.asarray(sorted(selected), dtype=int)


def select_measurement_grid(time, noisy_response, noise_stddev, *, mandatory_times=np.empty(0), config=SplineSelectionConfig()):
    """Apply the manuscript spline/gradient-zone/score-duration selector."""
    del mandatory_times  # Span boundaries are retained without a post-hoc event union.
    time, response, noise = map(lambda x: np.asarray(x, float).reshape(-1), (time, noisy_response, noise_stddev))
    if not (len(time) == len(response) == len(noise)) or len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError("time, response, and noise must be aligned with strictly increasing time")
    smooth = _fit_spline(time, response, noise, config.smoothing_factor)
    score = _score(time, smooth, config)
    labels = _zones(score, config)
    spans, selected = _allocate(time, score, labels, config)
    selected = _refine_high(time, smooth, spans, selected, config.high_tolerance)
    return MeasurementGridSelection(time, response, noise, smooth, score, labels, selected)
