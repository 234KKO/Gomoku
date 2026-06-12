import logging
from pathlib import Path

import numpy as np

from .legacy import LegacyOpenCVVision
from .observation import BoardObservation
from .onnx_backend import OnnxPatchVision


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "vision" / "board_state_patch_v1.onnx"
DEFAULT_BOARD_QUAD_PATH = PROJECT_ROOT / "data" / "vision" / "board_quad.json"


def create_default_backend(
    model_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
    quad_path: str | Path = DEFAULT_BOARD_QUAD_PATH,
    onnx_backend_factory=OnnxPatchVision,
    legacy_backend_factory=LegacyOpenCVVision,
):
    model_path = Path(model_path)
    quad_path = Path(quad_path)
    if model_path.exists() and quad_path.exists():
        try:
            logger.info("using ONNX patch vision backend model=%s quad=%s", model_path, quad_path)
            return onnx_backend_factory(model_path, quad_path)
        except Exception as exc:
            logger.warning("ONNX patch vision unavailable, falling back to legacy OpenCV: %s", exc)
    return legacy_backend_factory()


class VisionEngine:
    def __init__(self, backend=None):
        self.backend = backend if backend is not None else create_default_backend()

    def observe(self, frame_bgr: np.ndarray) -> BoardObservation:
        return self.backend.observe(frame_bgr)
