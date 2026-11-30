import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _pipeline_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_full_pipeline.py"
    spec = importlib.util.spec_from_file_location("mdgsm_run_full_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_final_response_diagnostics_write_complete_grid_metrics(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    module = _pipeline_module()

    class Model:
        def latent_moments(self, query):
            return np.asarray([0.0, 1.0, 2.0]), np.full(3, 0.1)

    class Evaluator:
        full = SimpleNamespace(dtype="float64", device=torch.device("cpu"))

        def __call__(self, parameters):
            base = torch.as_tensor([0.0, 1.0, 2.0], dtype=parameters.dtype)
            return base[None, :] + 0.01 * parameters[:, :1]

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    np.savez_compressed(checkpoint / "parameter_samples.npz", samples=np.linspace(.5, 1.5, 8)[:, None])
    dataset = SimpleNamespace(
        key="T1",
        clean_response=np.asarray([0.0, 1.0, 2.0]),
        measurement_indices=np.asarray([0, 1, 2]),
    )
    path, summary = module._final_response_diagnostics(
        sampler=SimpleNamespace(models=(Model(),), query_features=(np.zeros((3, 1)),)),
        evaluator=Evaluator(),
        datasets=(dataset,),
        checkpoint=checkpoint,
        output_dir=tmp_path / "output",
        batch_size=4,
    )
    assert path.is_file()
    assert (tmp_path / "output" / "final_response_bands.npz").is_file()
    assert summary["curves"][0]["curve"] == "T1"
    assert summary["point_weighted"]["gp"]["coverage_95_percent"] == 100.0
    assert summary["point_weighted"]["gp"]["rmse"] == pytest.approx(0.0)
    assert summary["point_weighted"]["gp"]["peak_absolute_truth"] == pytest.approx(2.0)


def test_diagnostics_reuse_training_graph_including_partial_batch(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    from model_distillation_gsm.distillation import ReducedVEVPEvaluator
    from model_distillation_gsm.distillation.evaluator import _solve_batched_group

    datasets = tuple(SimpleNamespace(
        key=key, integration_time=np.array([0., .05, .1]),
        integration_strain=np.array([0., .02, .03]), measurement_indices=np.arange(3),
        clean_response=np.zeros(3),
    ) for key in ("T1", "T3"))
    evaluator = ReducedVEVPEvaluator(datasets, device="cpu", dtype="float64")

    def backend(graph, inputs):
        evaluator.full.compile_count += 1
        return graph.forward

    evaluator.full._group_solver = torch.compile(
        _solve_batched_group, backend=backend, dynamic=False, fullgraph=True)
    nominal = np.array([.7, .28, 80., .035, .1, .16, .3])
    training_parameters = torch.tensor(np.tile(nominal, (4, 1)), requires_grad=True)
    evaluator(training_parameters).square().mean().backward()
    training_graphs = evaluator.compile_count
    assert training_graphs == 2

    parameters = nominal[None, :] * np.linspace(.95, 1.05, 7)[:, None]
    eager = ReducedVEVPEvaluator(datasets, device="cpu", dtype="float64")
    with torch.no_grad():
        expected = eager(torch.tensor(parameters)).numpy()
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    np.savez_compressed(checkpoint / 'parameter_samples.npz', samples=parameters)

    class Model:
        def latent_moments(self, query):
            return np.zeros(3), np.ones(3)

    _pipeline_module()._final_response_diagnostics(
        sampler=SimpleNamespace(models=(Model(), Model()), query_features=(None, None)),
        evaluator=evaluator, datasets=datasets, checkpoint=checkpoint,
        output_dir=tmp_path / 'diagnostics', batch_size=4)

    assert evaluator.compile_count == training_graphs
    with np.load(tmp_path / 'diagnostics/final_response_bands.npz') as bands:
        np.testing.assert_allclose(bands['nf_mean'], expected.mean(0), rtol=1e-12, atol=1e-14)
        lo, hi = np.quantile(expected, [.025, .975], axis=0)
        np.testing.assert_allclose(bands['nf_lower_95'], lo, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(bands['nf_upper_95'], hi, rtol=1e-12, atol=1e-14)
    assert 'NF responses 7/7' in capsys.readouterr().out
