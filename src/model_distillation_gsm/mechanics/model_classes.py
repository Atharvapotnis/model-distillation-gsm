"""The five nested incompressible material classes used in the paper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .incompressible_numpy import GSMParameters


@dataclass(frozen=True)
class ModelClass:
    label: str
    active_fields: tuple[str, ...]

    @property
    def parameter_count(self) -> int:
        return len(self.active_fields)


MODEL_CLASSES = {
    "E": ModelClass("E", ("G",)),
    "VE": ModelClass("VE", ("G", "G_mw_0", "g_mw_0")),
    "VEEP": ModelClass("VEEP", ("G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso")),
    "EVP": ModelClass("EVP", ("G", "sigma_y", "H_kin", "eta_p")),
    "VEVP": ModelClass(
        "VEVP", ("G", "G_mw_0", "g_mw_0", "sigma_y", "H_iso", "H_kin", "eta_p")
    ),
}


def get_model_class(label: str) -> ModelClass:
    try:
        return MODEL_CLASSES[label.strip().upper()]
    except KeyError as exc:
        raise KeyError(f"Unknown class {label!r}; choose from {tuple(MODEL_CLASSES)}") from exc


def embed_parameters(label: str, values: Mapping[str, float]) -> GSMParameters:
    """Embed an active class in VEVP without imposing priors on active values."""
    model = get_model_class(label)
    missing = set(model.active_fields) - set(values)
    if missing:
        raise ValueError(f"Missing active parameters for {model.label}: {sorted(missing)}")
    nonpositive = [name for name in model.active_fields if float(values[name]) <= 0.0]
    if nonpositive:
        raise ValueError(f"Active parameters must be strictly positive: {nonpositive}")
    visco = model.label in {"VE", "VEEP", "VEVP"}
    plastic = model.label in {"VEEP", "EVP", "VEVP"}
    return GSMParameters(
        G=float(values["G"]),
        G_mw=np.asarray([values.get("G_mw_0", 0.0) if visco else 0.0]),
        g_mw=np.asarray([values.get("g_mw_0", 1.0) if visco else 1.0]),
        sigma_y=float(values.get("sigma_y", 1.0e12) if plastic else 1.0e12),
        eta_p=float(values.get("eta_p", 0.0) if model.label in {"EVP", "VEVP"} else 0.0),
        H_iso=float(values.get("H_iso", 0.0) if model.label in {"VEEP", "VEVP"} else 0.0),
        H_kin=float(values.get("H_kin", 0.0) if model.label in {"EVP", "VEVP"} else 0.0),
    )
