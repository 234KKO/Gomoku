from __future__ import annotations

from dataclasses import dataclass

from wuziqi_detector.domain.model import AutoPlayState, BoardSnapshot, RecommendationResult, ThinkingState


def _int_tuple(value, expected_len: int) -> tuple[int, ...] | None:
    if value is None:
        return None
    normalized = tuple(int(item) for item in value)
    if len(normalized) != expected_len:
        raise ValueError(f"expected {expected_len} integers")
    return normalized


@dataclass(frozen=True)
class BoardState:
    current: BoardSnapshot | None = None
    move_history: tuple[tuple[int, int, int], ...] = ()

    @classmethod
    def from_snapshot(cls, snapshot: BoardSnapshot | None) -> BoardState:
        if snapshot is None:
            return cls()
        return cls(current=snapshot, move_history=snapshot.move_history)


@dataclass(frozen=True)
class RecommendationState:
    in_progress: bool = False
    request_id: int = 0
    result: RecommendationResult | None = None
    pending_result: RecommendationResult | None = None

    def start_next(self) -> RecommendationState:
        return RecommendationState(in_progress=True, request_id=self.request_id + 1)

    def accept_result(self, request_id: int, result: RecommendationResult) -> RecommendationState:
        if not self.in_progress or request_id != self.request_id:
            return self
        return RecommendationState(in_progress=False, request_id=request_id, result=result)


@dataclass(frozen=True)
class CaptureState:
    tracked_region_rect: tuple[int, int, int, int] | None = None
    tracked_region_logical_size: tuple[int, int] | None = None
    last_capture_scaled_rect: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracked_region_rect", _int_tuple(self.tracked_region_rect, 4))
        object.__setattr__(
            self,
            "tracked_region_logical_size",
            _int_tuple(self.tracked_region_logical_size, 2),
        )
        object.__setattr__(self, "last_capture_scaled_rect", _int_tuple(self.last_capture_scaled_rect, 4))


@dataclass(frozen=True)
class ApplicationState:
    board: BoardState
    recommendation: RecommendationState
    thinking: ThinkingState
    auto_play: AutoPlayState
    capture: CaptureState

    @classmethod
    def initial(cls) -> ApplicationState:
        return cls(
            board=BoardState(),
            recommendation=RecommendationState(),
            thinking=ThinkingState(),
            auto_play=AutoPlayState(),
            capture=CaptureState(),
        )

    def with_board(self, snapshot: BoardSnapshot | None) -> ApplicationState:
        return ApplicationState(
            board=BoardState.from_snapshot(snapshot),
            recommendation=self.recommendation,
            thinking=self.thinking,
            auto_play=self.auto_play,
            capture=self.capture,
        )
