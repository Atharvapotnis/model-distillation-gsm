from types import SimpleNamespace

import numpy as np

from model_distillation_gsm.calibration import vevp


def test_calibration_residual_uses_complete_measurement_grid_observed_rms(monkeypatch) -> None:
    data = SimpleNamespace(
        measurement_indices=np.array([0, 1, 2, 3]),
        gp_training_indices=np.array([0, 2]),
        noisy_response=np.array([3.0, 4.0, 0.0, 0.0]),
    )
    # Complete-grid observed RMS is sqrt((3^2+4^2)/4) = 2.5.
    monkeypatch.setattr(vevp, "predict_curves", lambda theta, datasets: (np.array([5.5, 0.0, 2.5, 0.0]),))
    residual = vevp._residual(np.ones(7), (data,), 1.0e6)
    np.testing.assert_allclose(residual, [1.0, 1.0])


def test_calibration_contract_rejects_nonpaper_residual_scaling() -> None:
    try:
        vevp.CalibrationConfig(residual_scale_mode="observed_noise_model")
    except ValueError as error:
        assert "observed_rms" in str(error)
    else:
        raise AssertionError("Nonpaper residual scaling was accepted")
