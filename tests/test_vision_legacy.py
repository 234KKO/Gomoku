import numpy as np

from wuziqi_detector.detector import BoardDetectionResult, UNKNOWN_STONE
from wuziqi_detector.vision.engine import VisionEngine
from wuziqi_detector.vision.legacy import LegacyOpenCVVision


def _result(found=True):
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = UNKNOWN_STONE
    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    return BoardDetectionResult(
        found=found,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        method="unit",
        stones=stones if found else None,
    )


def test_legacy_adapter_returns_observation_from_detection(monkeypatch):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    adapter = LegacyOpenCVVision()
    monkeypatch.setattr(
        "wuziqi_detector.vision.legacy.detect_board",
        lambda image: _result(found=True),
    )

    observation = adapter.observe(frame)

    assert observation.found is True
    assert observation.source == "legacy_opencv"
    assert observation.frame_id == 1
    assert observation.stones.shape == (15, 15)
    assert observation.confidence.shape == (15, 15)
    assert bool(observation.unknown_mask[7, 7]) is True


def test_legacy_adapter_preserves_board_geometry(monkeypatch):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    adapter = LegacyOpenCVVision()
    detection = _result(found=True)
    detection.intersections[6, 8] = [80, 40]
    detection.horizontal_lines.extend([1.0, 2.0])
    detection.vertical_lines.extend([3.0, 4.0])
    monkeypatch.setattr(
        "wuziqi_detector.vision.legacy.detect_board",
        lambda image: detection,
    )

    observation = adapter.observe(frame)

    assert np.array_equal(observation.intersections, detection.intersections)
    assert observation.intersections is not detection.intersections
    assert observation.horizontal_lines == [1.0, 2.0]
    assert observation.vertical_lines == [3.0, 4.0]
    assert observation.method == "unit"


def test_legacy_adapter_returns_missing_observation_when_not_found(monkeypatch):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    adapter = LegacyOpenCVVision()
    monkeypatch.setattr(
        "wuziqi_detector.vision.legacy.detect_board",
        lambda image: _result(found=False),
    )

    observation = adapter.observe(frame)

    assert observation.found is False
    assert observation.stones is None
    assert observation.source == "legacy_opencv"


class FakeBackend:
    def __init__(self):
        self.calls = []

    def observe(self, frame):
        self.calls.append(frame.copy())
        return "observation"


def test_vision_engine_delegates_to_backend():
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    backend = FakeBackend()
    engine = VisionEngine()
    engine.backend = backend

    observation = engine.observe(frame)

    assert observation == "observation"
    assert len(backend.calls) == 1
