from __future__ import annotations

from dataclasses import dataclass

from .model import BoardSnapshot, RecommendationResult


@dataclass(frozen=True)
class BoardDetected:
    found: bool
    method: str


@dataclass(frozen=True)
class BoardSyncChanged:
    previous: BoardSnapshot | None
    current: BoardSnapshot
    reason: str


@dataclass(frozen=True)
class RecommendationStarted:
    request_id: int
    reason: str


@dataclass(frozen=True)
class RecommendationFinished:
    request_id: int
    result: RecommendationResult


@dataclass(frozen=True)
class AutoPlayRequested:
    request_id: int
    move: tuple[int, int]
    reason: str


@dataclass(frozen=True)
class AutoPlaySkipped:
    request_id: int
    reason: str
