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
