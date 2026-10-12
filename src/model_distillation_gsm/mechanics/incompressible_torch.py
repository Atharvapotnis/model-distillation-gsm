"""Differentiable Torch implementation of the incompressible GSM history."""

from __future__ import annotations

from typing import Literal, Mapping

import torch


def solve_history(
    time: torch.Tensor,
    amplitude: torch.Tensor,
    parameters: Mapping[str, torch.Tensor | float],
    case: Literal["UT", "EBT", "PS"],
) -> torch.Tensor:
    """Return the observable history while preserving autograd connectivity."""
    if time.ndim != 1 or amplitude.shape != time.shape or time.numel() == 0:
        raise ValueError("time and amplitude must be equal nonempty vectors")
    like = amplitude
    scalar = lambda name, default: torch.as_tensor(parameters.get(name, default), dtype=like.dtype, device=like.device)
    G, Gmw, tau = scalar("G", 0.0), scalar("G_mw_0", 0.0), scalar("g_mw_0", 1.0)
    sy, eta = scalar("sigma_y", 1e12), scalar("eta_p", 0.0)
    hiso, hkin = scalar("H_iso", 0.0), scalar("H_kin", 0.0)
    eye = torch.eye(3, dtype=like.dtype, device=like.device)
    zero = torch.zeros((3, 3), dtype=like.dtype, device=like.device)
    amw, alpha_i, alpha_ii, alpha_iii = zero, zero, like.new_zeros(()), zero
    outputs = []
    for i in range(time.numel()):
        value = amplitude[i]
        if case == "UT": strain = torch.diag(torch.stack((value, -value / 2, -value / 2)))
        elif case == "EBT": strain = torch.diag(torch.stack((value, value, -2 * value)))
        elif case == "PS": strain = torch.diag(torch.stack((value, -value, value * 0)))
        else: raise ValueError(f"Unknown loading case {case!r}")
        dt = like.new_zeros(()) if i == 0 else time[i] - time[i - 1]
        e = strain - alpha_i
        ratio = dt / tau
        amw_new = (amw + ratio * e) / (1 + ratio)
        scale = 1 / (1 + ratio)
        gbar = G + Gmw * scale
        trial = 2 * gbar * e - 2 * Gmw * scale * amw
        shifted = trial - hkin * alpha_iii
        norm = torch.linalg.vector_norm(shifted)
        f = torch.sqrt(like.new_tensor(1.5)) * norm - sy - hiso * alpha_ii
        denom = torch.sqrt(like.new_tensor(2 / 3)) * (eta / torch.clamp(dt, min=torch.finfo(like.dtype).eps) + hiso) + torch.sqrt(like.new_tensor(1.5)) * (2 * gbar + hkin)
        dg = torch.where((f > 0) & (dt > 0), f / denom, like.new_zeros(()))
        direction = shifted / torch.clamp(norm, min=torch.finfo(like.dtype).eps)
        delta = dg * direction
        alpha_i = alpha_i + delta
        alpha_ii = alpha_ii + torch.sqrt(like.new_tensor(2 / 3)) * dg
        alpha_iii = alpha_iii + delta
        amw = amw_new - (ratio / (1 + ratio)) * delta
        dev_stress = trial - 2 * gbar * delta
        pressure = dev_stress[1, 1] if case == "UT" else dev_stress[2, 2]
        stress = dev_stress - pressure * eye
        outputs.append(stress[0, 0] - stress[1, 1] if case == "PS" else (torch.diagonal(stress)[:2] if case == "EBT" else stress[0, 0]))
    return torch.stack(outputs)
