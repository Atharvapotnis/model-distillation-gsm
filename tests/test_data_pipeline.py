import numpy as np
import pytest

from model_distillation_gsm.data.noise import NoiseConfig, noise_standard_deviation, sample_observations, spawn_observation_streams
from model_distillation_gsm.data.measurement_grid import (
    MeasurementGridSelection,
    SplineSelectionConfig,
    select_measurement_grid,
)
from model_distillation_gsm.data.splits import partition_selected_grid


def test_noise_formula_and_seed_reproducibility():
    clean = np.array([0., .1, 1.])
    config = NoiseConfig(relative_stddev=.05, floor_fraction_of_peak=.01)
    np.testing.assert_allclose(noise_standard_deviation(clean, config), [.01, .01, .05])
    first, std1 = sample_observations(clean, rng=np.random.default_rng(42), config=config)
    second, std2 = sample_observations(clean, rng=np.random.default_rng(42), config=config)
    third, _ = sample_observations(clean, rng=np.random.default_rng(43), config=config)
    np.testing.assert_array_equal(first, second); np.testing.assert_array_equal(std1, std2)
    assert not np.array_equal(first, third)


def test_curve_noise_streams_are_reproducible_and_independent():
    streams_a = spawn_observation_streams(1729, 9)
    streams_b = spawn_observation_streams(1729, 9)
    clean = np.linspace(1.0, 2.0, 12)
    standardized_draws = []
    for stream in streams_a[:2]:
        observed, stddev = sample_observations(clean, rng=stream)
        standardized_draws.append((observed - clean) / stddev)
    assert not np.array_equal(standardized_draws[0], standardized_draws[1])
    for stream_a, stream_b in zip(spawn_observation_streams(1729, 9), streams_b, strict=True):
        np.testing.assert_array_equal(stream_a.standard_normal(16), stream_b.standard_normal(16))


def _selection(n=20):
    idx = np.arange(n)
    return MeasurementGridSelection(idx.astype(float), np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n), np.asarray((["low", "medium", "high"] * n)[:n]), idx)


def test_partition_is_70_30_disjoint_and_queries_use_100_percent():
    selection = _selection(20)
    split = partition_selected_grid(selection)
    assert len(split.gp_training_indices) == 14 and len(split.held_out_indices) == 6
    assert split.gp_training_indices[0] == 0 and split.gp_training_indices[-1] == 19
    assert not np.intersect1d(split.gp_training_indices, split.held_out_indices).size
    np.testing.assert_array_equal(np.sort(np.r_[split.gp_training_indices, split.held_out_indices]), split.measurement_indices)
    np.testing.assert_array_equal(split.posterior_query_indices, split.measurement_indices)
    np.testing.assert_array_equal(split.nf_training_indices, split.measurement_indices)


def test_spline_selection_preserves_endpoints_and_noisy_values():
    pytest.importorskip("scipy")
    time = np.linspace(0, 4, 401)
    clean = np.where(time <= 1, time, np.exp(-(time-1)))
    observed, std = sample_observations(clean, rng=np.random.default_rng(7))
    result = select_measurement_grid(time, observed, std, mandatory_times=np.array([0., 1., 4.]))
    assert 2 < len(result.selected_indices) < len(time)
    assert result.selected_indices[0] == 0
    assert result.selected_indices[-1] == len(time) - 1
    np.testing.assert_array_equal(result.noisy_response, observed)
    assert set(np.unique(result.zone_labels)) <= {"low", "medium", "high"}


def test_selection_is_deterministic_for_fixed_observations():
    pytest.importorskip("scipy")
    time = np.linspace(0, 2, 201); clean = np.sin(time)
    observed, std = sample_observations(clean, rng=np.random.default_rng(11))
    a = select_measurement_grid(time, observed, std)
    b = select_measurement_grid(time, observed, std)
    np.testing.assert_array_equal(a.selected_indices, b.selected_indices)
    np.testing.assert_array_equal(a.spline_response, b.spline_response)


def test_complete_nine_curve_dataset_contract(tmp_path):
    pytest.importorskip("scipy")
    from model_distillation_gsm.workflows.measurement_dataset import build_measurement_datasets, export_measurement_datasets
    truth = dict(G=.7, G_mw_0=.28, g_mw_0=80., sigma_y=.035, H_iso=.1, H_kin=.16, eta_p=.3)
    curves = build_measurement_datasets(truth, observation_seed=43)
    assert len(curves) == 9
    assert [len(curve.measurement_indices) for curve in curves] == [140, 406, 244, 171, 65, 65, 38, 63, 68]
    assert [int(curve.observation_stream_index) for curve in curves] == list(range(9))
    for curve in curves:
        np.testing.assert_array_equal(curve.posterior_query_indices, curve.measurement_indices)
        np.testing.assert_array_equal(curve.nf_training_indices, curve.measurement_indices)
        assert not np.intersect1d(curve.gp_training_indices, curve.held_out_indices).size
    manifest = export_measurement_datasets(curves, tmp_path, metadata={"test": True})
    assert manifest.is_file()
