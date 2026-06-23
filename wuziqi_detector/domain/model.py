from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, NamedTuple, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from wuziqi_detector.engine import EngineAnalysis
else:
    EngineAnalysis: TypeAlias = Any


MoveHistory: TypeAlias = Iterable[tuple[int, int, int]]


class Move(NamedTuple):
    row: int
    col: int


def _move_tuple(move: tuple[int, int] | Move | None) -> tuple[int, int] | None:
    if move is None:
        return None
    return (int(move[0]), int(move[1]))


def _move_sequence(moves: Iterable[tuple[int, int] | Move]) -> tuple[tuple[int, int], ...]:
    return tuple(move_tuple for move in moves if (move_tuple := _move_tuple(move)) is not None)


def _readonly_array(array: np.ndarray) -> np.ndarray:
    copied = np.asarray(array).copy()
    copied.setflags(write=False)
    return copied


@dataclass(frozen=True)
class BoardSnapshot:
    board: np.ndarray
    move_history: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "board", _readonly_array(self.board))
        object.__setattr__(
            self,
            "move_history",
            tuple((int(row), int(col), int(color)) for row, col, color in self.move_history),
        )

    @classmethod
    def from_board(
        cls,
        board: np.ndarray,
        move_history: MoveHistory | Iterable[tuple[int, int, int]] | None = None,
    ) -> BoardSnapshot:
        history = tuple((int(row), int(col), int(color)) for row, col, color in (move_history or ()))
        return cls(board=board, move_history=history)


@dataclass(frozen=True)
class DetectionSnapshot:
    found: bool
    stones: np.ndarray | None
    confidence: np.ndarray | None
    unknown_mask: np.ndarray | None
    method: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "found", bool(self.found))
        object.__setattr__(self, "stones", _readonly_array(self.stones) if self.stones is not None else None)
        object.__setattr__(
            self,
            "confidence",
            _readonly_array(self.confidence) if self.confidence is not None else None,
        )
        object.__setattr__(
            self,
            "unknown_mask",
            _readonly_array(self.unknown_mask) if self.unknown_mask is not None else None,
        )
        object.__setattr__(self, "method", str(self.method))

    @classmethod
    def from_observation(
        cls,
        *,
        found: bool,
        stones: np.ndarray | None,
        confidence: np.ndarray | None,
        unknown_mask: np.ndarray | None,
        method: str,
    ) -> DetectionSnapshot:
        return cls(
            found=found,
            stones=stones,
            confidence=confidence,
            unknown_mask=unknown_mask,
            method=method,
        )


@dataclass(frozen=True)
class RecommendationResult:
    move: tuple[int, int] | Move | None
    source: str
    status: str
    urgent_moves: Iterable[tuple[int, int] | Move] = ()
    engine_move: tuple[int, int] | Move | None = None
    candidates: Iterable[tuple[int, int] | Move] = ()
    analysis: EngineAnalysis | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "move", _move_tuple(self.move))
        object.__setattr__(self, "engine_move", _move_tuple(self.engine_move))
        object.__setattr__(self, "urgent_moves", _move_sequence(self.urgent_moves))
        object.__setattr__(self, "candidates", _move_sequence(self.candidates))


@dataclass(frozen=True)
class ThinkingState:
    in_progress: bool = False
    request_id: int = 0
    visual_untrusted: bool = False
    untrusted_reason: str | None = None
    board_snapshot: BoardSnapshot | None = None


@dataclass(frozen=True)
class AutoPlayState:
    pending_move: tuple[int, int] | None = None
    played_request_id: int | None = None
