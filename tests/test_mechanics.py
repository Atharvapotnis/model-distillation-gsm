import numpy as np
import pytest

from model_distillation_gsm.mechanics.incompressible_numpy import _initial, _step, _strain_tensor, solve_history
from model_distillation_gsm.mechanics.model_classes import MODEL_CLASSES, embed_parameters

TRUTH = dict(G=.7, G_mw_0=.28, g_mw_0=80., sigma_y=.035, H_iso=.1, H_kin=.16, eta_p=.3)


def test_five_nested_classes_and_inactive_mechanisms():
    assert tuple(MODEL_CLASSES) == ("E", "VE", "VEEP", "EVP", "VEVP")
    assert [x.parameter_count for x in MODEL_CLASSES.values()] == [1, 3, 5, 4, 7]
    e = embed_parameters("E", TRUTH)
    assert e.G_mw[0] == 0 and e.sigma_y == 1e12
    veep = embed_parameters("VEEP", TRUTH)
    assert veep.eta_p == 0 and veep.H_kin == 0
    evp = embed_parameters("EVP", TRUTH)
    assert evp.G_mw[0] == 0 and evp.H_iso == 0
    with pytest.raises(ValueError, match="strictly positive"):
        embed_parameters("VEVP", {**TRUTH, "eta_p": 0.0})


def test_torch_matches_numpy_and_is_differentiable():
    torch = pytest.importorskip("torch")
    from model_distillation_gsm.mechanics.incompressible_torch import solve_history as torch_solve
    time = np.linspace(0., 1., 41); amplitude = np.linspace(0., .02, 41)
    p = embed_parameters("VEVP", TRUTH)
    expected = solve_history(time, amplitude, p, "UT").observable
    G = torch.tensor(TRUTH["G"], dtype=torch.float64, requires_grad=True)
    actual = torch_solve(torch.tensor(time), torch.tensor(amplitude), {**TRUTH, "G": G}, "UT")
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=2e-13, atol=2e-13)
    actual.sum().backward()
    assert G.grad is not None and torch.isfinite(G.grad)


def test_time_refinement_converges():
    p = embed_parameters("VE", TRUTH)
    ends = []
    for dt in (.5, .25, .125):
        time = np.arange(0., 11. + dt / 2, dt)
        ends.append(solve_history(time, np.minimum(time, 1.) * 8e-4, p, "PS").observable[-1])
    assert abs(ends[2] - ends[1]) < abs(ends[1] - ends[0])


def test_post_yield_maxwell_state_obeys_paper_implicit_update():
    """Regression for Appendix equation: alpha_mw = trial - dt/(tau+dt) Delta epsilon_p."""
    p = embed_parameters("VEVP", TRUTH)
    old = _initial(p)
    strain = _strain_tensor(0.08, "PS")
    dt = 0.4

    _, updated, delta_gamma = _step(strain, dt, old, p)

    assert delta_gamma > 0.0, "The regression step must exercise the plastic correction"
    plastic_increment = updated.alpha_I - old.alpha_I
    ratio = dt / np.asarray(p.g_mw, dtype=float)
    trial_maxwell = (
        old.alpha_mw + ratio[:, None, None] * strain
    ) / (1.0 + ratio[:, None, None])
    expected = trial_maxwell - (
        ratio / (1.0 + ratio)
    )[:, None, None] * plastic_increment
    np.testing.assert_allclose(updated.alpha_mw, expected, rtol=1e-14, atol=1e-14)
