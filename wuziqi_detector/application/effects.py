from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from wuziqi_detector.engine import EngineSettings
else:
    EngineSettings: TypeAlias = Any


MoveHistory: TypeAlias = Iterable[tuple[int, int, int]]


@dataclass(frozen=True)
class StartEngineAnalysis:
    request_id: int
    board: np.ndarray
    own_color: int
    settings: EngineSettings
    move_history: MoveHistory
    engine_path: str | None

    def __post_init__(self) -> None:
        board = np.asarray(self.board).copy()
        board.setflags(write=False)
        object.__setattr__(self, "board", board)
        object.__setattr__(
            self,
            "move_history",
            tuple((int(row), int(col), int(color)) for row, col, color in self.move_history),
        )


@dataclass(frozen=True)
class ClickBoardPoint:
    move: tuple[int, int]
    screen_point: tuple[int, int]
    click_mode: str


@dataclass(frozen=True)
class CaptureRegion:
    rect: tuple[int, int, int, int]


ApplicationEffect = StartEngineAnalysis | ClickBoardPoint | CaptureRegion
