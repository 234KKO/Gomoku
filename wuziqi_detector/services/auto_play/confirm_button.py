from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ConfirmButtonDetection:
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    area: int


def detect_confirm_button(image_bgr: np.ndarray | None) -> ConfirmButtonDetection | None:
    if image_bgr is None or image_bgr.size == 0:
        return None

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    green = (
        (hue >= 35)
        & (hue <= 90)
        & (saturation >= 80)
        & (value >= 120)
    ).astype(np.uint8)

    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(green, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < 120:
            continue
        if width < 12 or height < 10:
            continue
        if width > image_bgr.shape[1] * 0.60 or height > image_bgr.shape[0] * 0.60:
            continue
        score = int(area)
        if best is None or score > best[0]:
            center_x, center_y = centroids[index]
            best = (
                score,
                ConfirmButtonDetection(
                    center=(int(round(center_x)), int(round(center_y))),
                    bbox=(int(x), int(y), int(width), int(height)),
                    area=int(area),
                ),
            )

    return None if best is None else best[1]
