from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Phase:
    name: str
    kind: str
    t_start: float
    t_stop: float
    value_start: float
    value_stop: float


@dataclass(frozen=True)
class TestCurve:
    key: str
    mode: str
    time: np.ndarray
    strain: np.ndarray
    phases: tuple[Phase, ...]

    @property
    def event_times(self) -> np.ndarray:
        return np.unique([x for p in self.phases for x in (p.t_start, p.t_stop)])


@dataclass(frozen=True)
class Protocol:
    name: str
    tests: tuple[TestCurve, ...]
