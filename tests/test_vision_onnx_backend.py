import numpy as np

from wuziqi_detector.vision.engine import create_default_backend
from wuziqi_detector.vision.manual_quad import save_board_quad
from wuziqi_detector.vision.observation import BoardStatePrediction
from wuziqi_detector.vision.onnx_backend import OnnxPatchVision


class FakeRecognizer:
    def __init__(self):
        self.normalized_images = []

    def recognize(self, normalized_bgr):
        self.normalized_images.append(normalized_bgr.copy())
        stones = np.zeros((15, 15), dtype=np.uint8)
        stones[7, 7] = 1
        confidence = np.full((15, 15), 0.95, dtype=np.float32)
        return BoardStatePrediction.from_stones(
            stones=stones,
            confidence=confidence,
            source="fake_onnx",
        )


def test_onnx_patch_vision_returns_observation_with_projected_intersections(tmp_path):
    model_path = tmp_path / "board_state_patch_v1.onnx"
    model_path.write_bytes(b"fake")
    quad_path = tmp_path / "board_quad.json"
    quad = np.array([[10, 20], [79, 20], [79, 89], [10, 89]], dtype=np.float32)
    save_board_quad(quad_path, quad)
    recognizer = FakeRecognizer()
    backend = OnnxPatchVision(
        model_path=model_path,
        quad_path=quad_path,
        recognizer_factory=lambda _model_path: recognizer,
        output_size=70,
    )
    frame = np.zeros((120, 100, 3), dtype=np.uint8)

    observation = backend.observe(frame)

    assert observation.found is True
    assert observation.source == "onnx_patch"
    assert observation.frame_id == 1
    assert observation.stones[7, 7] == 1
    assert observation.confidence[7, 7] == np.float32(0.95)
    assert observation.normalized_image.shape == (70, 70, 3)
    assert len(recognizer.normalized_images) == 1
    assert observation.intersections.shape == (15, 15, 2)
    assert np.allclose(observation.intersections[0, 0], [10, 20])
    assert np.allclose(observation.intersections[-1, -1], [79, 89])
    assert np.allclose(observation.intersections[7, 7], [44.5, 54.5])
    assert np.allclose(observation.board_quad, quad)
    assert observation.board_quad is not quad
    assert observation.method == "onnx_patch"


def test_onnx_patch_vision_returns_missing_when_quad_file_is_absent(tmp_path):
    model_path = tmp_path / "board_state_patch_v1.onnx"
    model_path.write_bytes(b"fake")
    backend = OnnxPatchVision(
        model_path=model_path,
        quad_path=tmp_path / "missing_quad.json",
        recognizer_factory=lambda _model_path: FakeRecognizer(),
    )

    observation = backend.observe(np.zeros((30, 30, 3), dtype=np.uint8))

    assert observation.found is False
    assert observation.source == "onnx_patch"
    assert observation.stones is None


def test_create_default_backend_uses_calibrated_rule_when_quad_exists_by_default(tmp_path):
    model_path = tmp_path / "board_state_patch_v1.onnx"
    model_path.write_bytes(b"fake")
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(quad_path, np.zeros((4, 2), dtype=np.float32))
    created = []

    def calibrated_factory(quad_path_arg):
        created.append(quad_path_arg)
        return "calibrated-backend"

    backend = create_default_backend(
        model_path=model_path,
        quad_path=quad_path,
        onnx_backend_factory=lambda _model_path, _quad_path: "onnx-backend",
        calibrated_backend_factory=calibrated_factory,
        legacy_backend_factory=lambda: "legacy-backend",
    )

    assert backend == "calibrated-backend"
    assert created == [quad_path]


def test_create_default_backend_uses_onnx_when_explicitly_enabled(tmp_path):
    model_path = tmp_path / "board_state_patch_v1.onnx"
    model_path.write_bytes(b"fake")
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(quad_path, np.zeros((4, 2), dtype=np.float32))
    created = []

    def onnx_factory(model_path_arg, quad_path_arg):
        created.append((model_path_arg, quad_path_arg))
        return "onnx-backend"

    backend = create_default_backend(
        model_path=model_path,
        quad_path=quad_path,
        use_onnx=True,
        onnx_backend_factory=onnx_factory,
        calibrated_backend_factory=lambda _quad_path: "calibrated-backend",
        legacy_backend_factory=lambda: "legacy-backend",
    )

    assert backend == "onnx-backend"
    assert created == [(model_path, quad_path)]


def test_create_default_backend_falls_back_to_calibrated_when_onnx_fails(tmp_path):
    model_path = tmp_path / "board_state_patch_v1.onnx"
    model_path.write_bytes(b"fake")
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(quad_path, np.zeros((4, 2), dtype=np.float32))

    backend = create_default_backend(
        model_path=model_path,
        quad_path=quad_path,
        use_onnx=True,
        onnx_backend_factory=lambda _model_path, _quad_path: (_ for _ in ()).throw(RuntimeError("boom")),
        calibrated_backend_factory=lambda _quad_path: "calibrated-backend",
        legacy_backend_factory=lambda: "legacy-backend",
    )

    assert backend == "calibrated-backend"


def test_create_default_backend_falls_back_to_legacy_without_model_or_quad(tmp_path):
    backend = create_default_backend(
        model_path=tmp_path / "missing.onnx",
        quad_path=tmp_path / "missing_quad.json",
        onnx_backend_factory=lambda _model_path, _quad_path: "onnx-backend",
        calibrated_backend_factory=lambda _quad_path: "calibrated-backend",
        legacy_backend_factory=lambda: "legacy-backend",
    )

    assert backend == "legacy-backend"
