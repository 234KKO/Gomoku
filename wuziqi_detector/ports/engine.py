from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from wuziqi_detector.engine import EngineAnalysis, EngineSettings
else:
    EngineAnalysis: TypeAlias = Any
    EngineSettings: TypeAlias = Any


class AnalysisEnginePort(Protocol):
    def analyze(
        self,
        board: np.ndarray,
        own_color: int,
        settings: EngineSettings,
        timeout_ms: int,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None = None,
        time_left_ms: int | None = None,
    ) -> EngineAnalysis:
        ...


class EngineFactoryPort(Protocol):
    def get(self, engine_path: str | Path | None) -> AnalysisEnginePort | None:
        ...
