from __future__ import annotations

from typing import Protocol

from wuziqi_detector.domain.model import DetectionSnapshot


class VisionPort(Protocol):
    def observe(self, image) -> DetectionSnapshot:
        ...
