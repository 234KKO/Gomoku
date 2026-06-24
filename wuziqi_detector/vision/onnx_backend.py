from pathlib import Path

import cv2
import numpy as np

from .manual_quad import load_board_quad
from .metadata import load_model_metadata
from .normalizer import BoardNormalizer
from .observation import BoardObservation
from .recognizer import OnnxPatchStateRecognizer
from .profile import BoardProfile, DEFAULT_BOARD_PROFILE_NAME, get_board_profile


class OnnxPatchVision:
    def __init__(
        self,
        model_path: str | Path,
        quad_path: str | Path | None = None,
        profile: BoardProfile | None = None,
        recognizer_factory=None,
        output_size: int = 512,
        metadata_path: str | Path | None = None,
    ):
        self.profile = profile or get_board_profile(DEFAULT_BOARD_PROFILE_NAME)
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(str(self.model_path))
        self.quad_path = Path(quad_path) if quad_path is not None else self.profile.board_quad_path
        self.metadata_path = Path(metadata_path) if metadata_path is not None else self.model_path.parent / "metadata.json"
        self.metadata = load_model_metadata(self.metadata_path)
        self.normalizer = BoardNormalizer(output_size=output_size)
        if recognizer_factory is None:
            self.recognizer = OnnxPatchStateRecognizer(self.model_path, metadata=self.metadata)
        else:
            self.recognizer = recognizer_factory(self.model_path)
        self._frame_id = 0

    def observe(self, frame_bgr: np.ndarray) -> BoardObservation:
        self._frame_id += 1
        if not self.quad_path.exists():
            return BoardObservation.missing(
                frame_id=self._frame_id,
                source="onnx_patch",
            )

        quad = load_board_quad(self.quad_path)
        normalized = self.normalizer.normalize(frame_bgr, quad)
        prediction = self.recognizer.recognize(normalized)
        intersections = self._project_standard_intersections(quad)
        return BoardObservation(
            found=True,
            stones=prediction.stones.copy(),
            confidence=prediction.confidence.copy(),
            unknown_mask=prediction.unknown_mask.copy(),
            board_quad=quad.copy(),
            frame_id=self._frame_id,
            source="onnx_patch",
            normalized_image=normalized,
            intersections=intersections,
            method="onnx_patch",
        )

    def _project_standard_intersections(self, quad: np.ndarray) -> np.ndarray:
        source = np.array(
            [
                [0, 0],
                [self.normalizer.output_size - 1, 0],
                [self.normalizer.output_size - 1, self.normalizer.output_size - 1],
                [0, self.normalizer.output_size - 1],
            ],
            dtype=np.float32,
        )
        target = np.asarray(quad, dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(source, target)
        points = self.normalizer.standard_intersections().reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(points, matrix)
        return projected.reshape(15, 15, 2).astype(np.float32, copy=False)
