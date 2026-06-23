from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class CapturedImage:
    image: np.ndarray
    scaled_rect: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        image = np.asarray(self.image).copy()
        image.setflags(write=False)
        scaled_rect = tuple(int(value) for value in self.scaled_rect)
        if len(scaled_rect) != 4:
            raise ValueError("scaled_rect must contain four integers")
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "scaled_rect", scaled_rect)


class ScreenCapturePort(Protocol):
    def capture_region(self, rect: tuple[int, int, int, int]) -> CapturedImage:
        ...
