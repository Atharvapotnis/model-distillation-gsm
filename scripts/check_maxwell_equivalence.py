#!/usr/bin/env python3
"""Focused regression check for the paper's corrected Maxwell state update."""

from types import SimpleNamespace

import numpy as np

from model_distillation_gsm.distillation import BatchedVEVPEvaluator
from model_distillation_gsm.mechanics import embed_parameters, solve_history
from model_distillation_gsm.mechanics.incompressible_numpy import _initial, _step, _strain_tensor
from model_distillation_gsm.mechanics.incompressible_torch import solve_history as solve_history_torch
from model_distillation_gsm.protocols import build_protocol_grids, build_t1_t5_virgin_protocol


TRUTH = {
    "G": 0.7,
    "G_mw_0": 0.28,
    "g_mw_0": 80.0,
    "sigma_y": 0.035,
    "H_iso": 0.1,
    "H_kin": 0.16,
    "eta_p": 0.3,
}


def main() -> None:
    import torch

    parameters = embed_parameters("VEVP", TRUTH)

    # Directly test the paper equation at a yielded step.
    old = _initial(parameters)
    strain = _strain_tensor(0.08, "PS")
    dt = 0.4
    _, updated, delta_gamma = _step(strain, dt, old, parameters)
    assert delta_gamma > 0.0
    plastic_increment = updated.alpha_I - old.alpha_I
    ratio = dt / np.asarray(parameters.g_mw)
    trial = (old.alpha_mw + ratio[:, None, None] * strain) / (1 + ratio[:, None, None])
    expected = trial - (ratio / (1 + ratio))[:, None, None] * plastic_increment
    np.testing.assert_allclose(updated.alpha_mw, expected, rtol=1e-14, atol=1e-14)

    # Exercise every paper integration trajectory in both Torch solvers.
    curves = build_protocol_grids(build_t1_t5_virgin_protocol()).tests
    datasets = tuple(
        SimpleNamespace(
            key=curve.key,
            integration_time=curve.time,
            integration_strain=curve.strain,
            measurement_indices=np.arange(len(curve.time)),
        )
        for curve in curves
    )
    truth_vector = np.asarray([TRUTH[name] for name in BatchedVEVPEvaluator.parameter_names])
    evaluator = BatchedVEVPEvaluator(datasets, device="cpu", dtype=torch.float64)
    batched = evaluator(torch.tensor(truth_vector[None, :], dtype=torch.float64)).detach().numpy()[0]

    numpy_curves = []
    offset = 0
    for curve in curves:
        reference = solve_history(curve.time, curve.strain, parameters, curve.mode).observable
        torch_curve = solve_history_torch(
            torch.tensor(curve.time, dtype=torch.float64),
            torch.tensor(curve.strain, dtype=torch.float64),
            TRUTH,
            curve.mode,
        ).detach().numpy()
        np.testing.assert_allclose(torch_curve, reference, rtol=3e-13, atol=3e-13)
        np.testing.assert_allclose(
            batched[offset : offset + len(reference)], reference, rtol=3e-13, atol=3e-13
        )
        numpy_curves.append(reference)
        offset += len(reference)

    reference_all = np.concatenate(numpy_curves)
    maximum_error = float(np.max(np.abs(batched - reference_all)))
    print(f"[PASS] paper Maxwell state equation; yielded increment={delta_gamma:.12g}")
    print(f"[PASS] NumPy/Torch/batched agreement on 9 curves and {offset} points")
    print(f"[PASS] maximum batched absolute difference={maximum_error:.12g}")


if __name__ == "__main__":
    main()
