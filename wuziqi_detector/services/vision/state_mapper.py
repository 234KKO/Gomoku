from __future__ import annotations

from wuziqi_detector.domain.model import DetectionSnapshot


def detection_snapshot_from_observation(observation) -> DetectionSnapshot:
    method = getattr(observation, "method", None) or getattr(observation, "source", "vision")
    return DetectionSnapshot.from_observation(
        found=getattr(observation, "found", False),
        stones=getattr(observation, "stones", None),
        confidence=getattr(observation, "confidence", None),
        unknown_mask=getattr(observation, "unknown_mask", None),
        method=method,
    )
