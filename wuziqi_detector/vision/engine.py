import logging
import os
from pathlib import Path

import numpy as np

from .calibrated_rule import CalibratedRuleVision
from .legacy import LegacyOpenCVVision
from .observation import BoardObservation
from .onnx_backend import OnnxPatchVision
from .profile import BoardProfile, DEFAULT_BOARD_PROFILE_NAME, get_board_profile


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "vision" / "board_state_patch_v1.onnx"
ONNX_VISION_ENV_VAR = "WUZIQI_USE_ONNX_VISION"


def onnx_vision_enabled(value: str | None = None) -> bool:
    if value is None:
        value = os.environ.get(ONNX_VISION_ENV_VAR, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def create_default_backend(
    model_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
    quad_path: str | Path | None = None,
    profile: BoardProfile | None = None,
    use_onnx: bool | None = None,
    onnx_backend_factory=OnnxPatchVision,
    calibrated_backend_factory=CalibratedRuleVision,
    legacy_backend_factory=LegacyOpenCVVision,
):
    profile = profile or get_board_profile(DEFAULT_BOARD_PROFILE_NAME)
    model_path = Path(model_path)
    quad_path = Path(quad_path) if quad_path is not None else profile.board_quad_path
    if use_onnx is None:
        use_onnx = onnx_vision_enabled()
    if use_onnx and model_path.exists() and quad_path.exists():
        try:
            logger.info("using ONNX patch vision backend model=%s quad=%s", model_path, quad_path)
            try:
                return onnx_backend_factory(model_path, quad_path, profile)
            except TypeError:
                return onnx_backend_factory(model_path, quad_path)
        except Exception as exc:
            logger.warning("ONNX patch vision unavailable, falling back to calibrated rules: %s", exc)
    if quad_path.exists():
        try:
            logger.info("using calibrated rule vision backend quad=%s", quad_path)
            try:
                return calibrated_backend_factory(quad_path, profile)
            except TypeError:
                return calibrated_backend_factory(quad_path)
        except Exception as exc:
            logger.warning("calibrated rule vision unavailable, falling back to legacy OpenCV: %s", exc)
    try:
        return legacy_backend_factory(profile)
    except TypeError:
        return legacy_backend_factory()


class VisionEngine:
    def __init__(self, backend=None, use_onnx: bool | None = None, profile: BoardProfile | None = None):
        self.backend = backend if backend is not None else create_default_backend(use_onnx=use_onnx, profile=profile)

    def observe(self, frame_bgr: np.ndarray) -> BoardObservation:
        return self.backend.observe(frame_bgr)

    def reset_lock(self):
        if hasattr(self.backend, "reset_lock"):
            self.backend.reset_lock()
