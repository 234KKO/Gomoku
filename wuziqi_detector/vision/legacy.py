import numpy as np

from wuziqi_detector.detector import UNKNOWN_STONE, detect_board

from .observation import BoardObservation


class LegacyOpenCVVision:
    def __init__(self):
        self._frame_id = 0

    def observe(self, frame_bgr: np.ndarray) -> BoardObservation:
        self._frame_id += 1
        result = detect_board(frame_bgr)
        if not result.found or result.stones is None:
            return BoardObservation.missing(
                frame_id=self._frame_id,
                source="legacy_opencv",
            )

        confidence = np.ones(result.stones.shape, dtype=np.float32)
        confidence[result.stones == UNKNOWN_STONE] = 0.0
        return BoardObservation(
            found=True,
            stones=result.stones.copy(),
            confidence=confidence,
            unknown_mask=(result.stones == UNKNOWN_STONE),
            board_quad=None,
            frame_id=self._frame_id,
            source="legacy_opencv",
            debug_image=result.debug_edges,
            intersections=result.intersections.copy(),
            horizontal_lines=list(result.horizontal_lines),
            vertical_lines=list(result.vertical_lines),
            method=result.method,
        )
