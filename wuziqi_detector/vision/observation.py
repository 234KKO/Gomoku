from dataclasses import dataclass

import numpy as np

UNKNOWN_STONE = 3


@dataclass(frozen=True)
class BoardLocation:
    found: bool
    quad: np.ndarray | None
    confidence: float
    source: str

    @classmethod
    def missing(cls, source: str) -> "BoardLocation":
        return cls(found=False, quad=None, confidence=0.0, source=source)


@dataclass(frozen=True)
class BoardStatePrediction:
    stones: np.ndarray
    confidence: np.ndarray
    class_probs: np.ndarray | None
    unknown_mask: np.ndarray
    source: str

    @classmethod
    def from_stones(
        cls,
        stones: np.ndarray,
        confidence: np.ndarray | None = None,
        source: str = "unknown",
    ) -> "BoardStatePrediction":
        if confidence is None:
            confidence = np.ones(stones.shape, dtype=np.float32)
        return cls(
            stones=stones.copy(),
            confidence=confidence.astype(np.float32, copy=True),
            class_probs=None,
            unknown_mask=(stones == UNKNOWN_STONE),
            source=source,
        )


@dataclass(frozen=True)
class BoardObservation:
    found: bool
    stones: np.ndarray | None
    confidence: np.ndarray | None
    unknown_mask: np.ndarray | None
    board_quad: np.ndarray | None
    frame_id: int
    source: str
    normalized_image: np.ndarray | None = None
    debug_image: np.ndarray | None = None
    intersections: np.ndarray | None = None
    horizontal_lines: list[float] | None = None
    vertical_lines: list[float] | None = None
    method: str | None = None

    @classmethod
    def missing(cls, frame_id: int, source: str) -> "BoardObservation":
        return cls(
            found=False,
            stones=None,
            confidence=None,
            unknown_mask=None,
            board_quad=None,
            frame_id=frame_id,
            source=source,
        )
