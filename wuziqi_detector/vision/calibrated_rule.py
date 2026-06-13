from dataclasses import dataclass

import cv2
import numpy as np

from .observation import BoardStatePrediction

EMPTY = 0
BLACK = 1
WHITE = 2
UNKNOWN = 3


@dataclass(frozen=True)
class CellEvidence:
    dark_ratio: np.float32
    bright_ratio: np.float32
    mean_value: np.float32
    vivid_ratio: np.float32
    edge_ratio: np.float32

    def to_stone(self) -> tuple[int, np.float32]:
        if self.vivid_ratio > np.float32(0.18):
            return UNKNOWN, np.float32(0.0)
        if self.dark_ratio > np.float32(0.42) and self.mean_value < np.float32(125.0):
            confidence = min(0.99, 0.70 + float(self.dark_ratio) * 0.35)
            return BLACK, np.float32(confidence)
        if (
            self.bright_ratio > np.float32(0.34)
            and self.dark_ratio < np.float32(0.35)
            and self.mean_value > np.float32(170.0)
        ):
            confidence = min(0.99, 0.70 + float(self.bright_ratio) * 0.35)
            return WHITE, np.float32(confidence)
        if self.edge_ratio > np.float32(0.45):
            return UNKNOWN, np.float32(0.0)
        return EMPTY, np.float32(0.90)


class GridRuleSampler:
    def __init__(
        self,
        grid_size: int = 15,
        patch_radius_ratio: float = 0.34,
        obstruction_saturation: int = 130,
    ) -> None:
        self.grid_size = grid_size
        self.patch_radius_ratio = patch_radius_ratio
        self.obstruction_saturation = obstruction_saturation

    def sample(self, normalized_bgr: np.ndarray) -> BoardStatePrediction:
        stones = np.full((self.grid_size, self.grid_size), EMPTY, dtype=np.uint8)
        confidence = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        height, width = normalized_bgr.shape[:2]
        xs = np.linspace(0, width - 1, self.grid_size)
        ys = np.linspace(0, height - 1, self.grid_size)
        spacing = min(
            width / max(1, self.grid_size - 1),
            height / max(1, self.grid_size - 1),
        )
        radius = max(2, int(round(spacing * self.patch_radius_ratio)))

        for row, y in enumerate(ys):
            for col, x in enumerate(xs):
                evidence = self._cell_evidence(
                    normalized_bgr,
                    center_x=int(round(x)),
                    center_y=int(round(y)),
                    radius=radius,
                )
                stone, cell_confidence = evidence.to_stone()
                stones[row, col] = stone
                confidence[row, col] = cell_confidence

        return BoardStatePrediction(
            stones=stones,
            confidence=confidence,
            class_probs=None,
            unknown_mask=(stones == UNKNOWN),
            source="calibrated_rule",
        )

    def _cell_evidence(
        self,
        normalized_bgr: np.ndarray,
        center_x: int,
        center_y: int,
        radius: int,
    ) -> CellEvidence:
        height, width = normalized_bgr.shape[:2]
        x0 = max(0, center_x - radius)
        x1 = min(width, center_x + radius + 1)
        y0 = max(0, center_y - radius)
        y1 = min(height, center_y + radius + 1)

        roi = normalized_bgr[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
        if roi.size == 0 or not np.any(mask):
            return CellEvidence(
                dark_ratio=np.float32(0.0),
                bright_ratio=np.float32(0.0),
                mean_value=np.float32(0.0),
                vivid_ratio=np.float32(0.0),
                edge_ratio=np.float32(0.0),
            )

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        masked_gray = gray[mask]
        dark_ratio = np.mean(masked_gray < 80)
        bright_ratio = np.mean(masked_gray > 210)

        return CellEvidence(
            dark_ratio=np.float32(dark_ratio),
            bright_ratio=np.float32(bright_ratio),
            mean_value=np.float32(np.mean(masked_gray)),
            vivid_ratio=self._vivid_obstruction_ratio(roi, mask),
            edge_ratio=self._edge_ratio(gray, mask),
        )

    def _vivid_obstruction_ratio(self, roi_bgr: np.ndarray, mask: np.ndarray) -> np.float32:
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        board_hue = (hue >= 20) & (hue <= 95)
        vivid = (saturation > self.obstruction_saturation) & ~board_hue
        return np.float32(np.mean(vivid[mask]))

    def _edge_ratio(self, gray_roi: np.ndarray, mask: np.ndarray) -> np.float32:
        edges = cv2.Canny(gray_roi, 50, 150)
        return np.float32(np.mean(edges[mask] > 0))
