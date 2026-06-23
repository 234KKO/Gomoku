import importlib
import subprocess
import sys
from typing import get_type_hints

import numpy as np
import pytest

from wuziqi_detector.domain.model import DetectionSnapshot
from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK
from wuziqi_detector.ports.books import AntiBookPort, OpeningBookPort
from wuziqi_detector.ports.capture import CapturedImage, ScreenCapturePort
from wuziqi_detector.ports.engine import AnalysisEnginePort, EngineFactoryPort
from wuziqi_detector.ports.input import BoardClickPort
from wuziqi_detector.ports.vision import VisionPort


class FakeEngine:
    def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
        return EngineAnalysis(move=(7, 7), lines=[EngineLine("1", "0", [(7, 7)])], candidates=[(7, 7)])


class FakeEngineFactory:
    def __init__(self):
        self.engine = FakeEngine()

    def get(self, engine_path):
        if engine_path is None:
            return None
        return self.engine


class FakeVision:
    def observe(self, image):
        return DetectionSnapshot.from_observation(
            found=True,
            stones=np.zeros((15, 15), dtype=np.uint8),
            confidence=None,
            unknown_mask=None,
            method="fake",
        )


class FakeClicker:
    def __init__(self):
        self.clicked = []

    def click(self, screen_point, click_mode):
        self.clicked.append((screen_point, click_mode))
        return True


class FakeCapture:
    def capture_region(self, rect):
        return CapturedImage(image=np.zeros((10, 10, 3), dtype=np.uint8), scaled_rect=rect)


class FakeBooks:
    def find_move(self, board, own_color, move_history):
        return (7, 7)

    def blocks(self, move_history, move):
        return False


def test_fake_engine_satisfies_analysis_engine_port():
    engine: AnalysisEnginePort = FakeEngine()

    analysis = engine.analyze(np.zeros((15, 15), dtype=np.uint8), BLACK, EngineSettings(), 1000)

    assert analysis.move == (7, 7)


def test_fake_engine_factory_satisfies_engine_factory_port():
    factory: EngineFactoryPort = FakeEngineFactory()

    engine = factory.get("fake-engine.exe")

    assert engine is not None
    assert factory.get(None) is None
    assert engine.analyze(np.zeros((15, 15), dtype=np.uint8), BLACK, EngineSettings(), 1000).move == (7, 7)


def test_fake_vision_satisfies_vision_port():
    vision: VisionPort = FakeVision()

    snapshot = vision.observe(object())

    assert snapshot.found is True
    assert snapshot.method == "fake"


def test_fake_clicker_satisfies_click_port():
    clicker: BoardClickPort = FakeClicker()

    assert clicker.click((10, 20), "single") is True


def test_fake_capture_satisfies_capture_port():
    capture: ScreenCapturePort = FakeCapture()

    result = capture.capture_region((1, 2, 3, 4))

    assert result.scaled_rect == (1, 2, 3, 4)


def test_captured_image_copies_image_and_normalizes_scaled_rect():
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    result = CapturedImage(image=image, scaled_rect=[1, 2, 3, 4])
    image[0, 0, 0] = 255

    assert result.image[0, 0, 0] == 0
    assert result.image.flags.writeable is False
    assert result.scaled_rect == (1, 2, 3, 4)
    with pytest.raises(ValueError):
        result.image[0, 0, 0] = 1


def test_fake_books_satisfies_book_ports():
    books: OpeningBookPort = FakeBooks()
    anti: AntiBookPort = FakeBooks()

    assert books.find_move(np.zeros((15, 15), dtype=np.uint8), BLACK, ()) == (7, 7)
    assert anti.blocks((), (7, 7)) is False


def test_importing_ports_does_not_load_engine_runtime_module():
    script = """
import importlib
import sys

importlib.import_module("wuziqi_detector.ports")
assert "wuziqi_detector.engine" not in sys.modules
"""

    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_engine_port_type_hints_are_runtime_resolvable_without_engine_import():
    sys.modules.pop("wuziqi_detector.ports.engine", None)
    sys.modules.pop("wuziqi_detector.engine", None)
    module = importlib.import_module("wuziqi_detector.ports.engine")

    hints = get_type_hints(module.AnalysisEnginePort.analyze)

    assert "settings" in hints
    assert "return" in hints
    assert "wuziqi_detector.engine" not in sys.modules
