from __future__ import annotations

from dataclasses import dataclass

from wuziqi_detector.domain.model import DetectionSnapshot, RecommendationResult


@dataclass(frozen=True)
class StartRecommendationCommand:
    reason: str


@dataclass(frozen=True)
class AcceptRecommendationCommand:
    request_id: int
    result: RecommendationResult


@dataclass(frozen=True)
class ObserveBoardCommand:
    snapshot: DetectionSnapshot
    own_color: int
    move_history: tuple[tuple[int, int, int], ...] = ()


ApplicationCommand = StartRecommendationCommand | AcceptRecommendationCommand | ObserveBoardCommand
