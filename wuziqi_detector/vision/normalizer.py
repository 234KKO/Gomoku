import cv2
import numpy as np


class BoardNormalizer:
    def __init__(self, output_size: int = 512):
        self.output_size = int(output_size)

    def normalize(self, frame_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
        source = np.asarray(quad, dtype=np.float32)
        target = np.array(
            [
                [0, 0],
                [self.output_size - 1, 0],
                [self.output_size - 1, self.output_size - 1],
                [0, self.output_size - 1],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(source, target)
        return cv2.warpPerspective(
            frame_bgr,
            matrix,
            (self.output_size, self.output_size),
            flags=cv2.INTER_LINEAR,
        )

    def standard_intersections(self) -> np.ndarray:
        values = np.linspace(0, self.output_size - 1, 15, dtype=np.float32)
        return np.array([[[x, y] for x in values] for y in values], dtype=np.float32)
