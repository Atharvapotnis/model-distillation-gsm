"""Canonical strain protocols and event-aware integration grids."""

from .integration_grid import IntegrationGridConfig, build_integration_grid, build_protocol_grids, evaluate_strain_path
from .t1_t5 import build_t1_t5_virgin_protocol
from .types import Phase, Protocol, TestCurve

__all__ = ["IntegrationGridConfig", "Phase", "Protocol", "TestCurve", "build_integration_grid", "build_protocol_grids", "build_t1_t5_virgin_protocol", "evaluate_strain_path"]
