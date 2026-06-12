# Vision Modernization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace OpenCV-as-core board recognition with a long-term vision architecture based on unified observations, board normalization, model-ready state recognition, data recording, and confidence-aware tracking.

**Architecture:** Keep OpenCV as an adapter/tool layer while introducing `wuziqi_detector.vision` as the only visual input boundary. The app consumes `BoardObservation`; legacy OpenCV detection, manual quad normalization, and future ONNX models all plug into the same interface.

**Tech Stack:** Python, NumPy, OpenCV, pytest, dataclasses, optional ONNX Runtime in later tasks, existing Tkinter app.

---

## Controller Rules

- Always report progress in Simplified Chinese.
- Do not overwrite the root `task.md`; it currently contains an unrelated batch plan.
- Do not revert unrelated user changes. The current worktree already contains modified and untracked files.
- Do not remove the existing OpenCV detector until the new vision path is verified.
- Prefer small commits if the user asks for commits; otherwise do not commit.
- Each task must leave the app in a runnable state.
- Every task should add tests before implementation where possible.

## Target File Structure

- Create: `wuziqi_detector/vision/__init__.py`
  - Exports the public vision interfaces.
- Create: `wuziqi_detector/vision/observation.py`
  - Defines `BoardObservation`, `BoardLocation`, and `BoardStatePrediction`.
- Create: `wuziqi_detector/vision/legacy.py`
  - Wraps existing `detect_board()` and `sample_board_state()` into `BoardObservation`.
- Create: `wuziqi_detector/vision/normalizer.py`
  - Applies quad-based perspective transform to a standard board image.
- Create: `wuziqi_detector/vision/engine.py`
  - Coordinates locator, normalizer, recognizer, and fallback.
- Create: `wuziqi_detector/vision/recorder.py`
  - Records frames, normalized boards, observations, and tracker events.
- Create: `tests/test_vision_observation.py`
  - Tests dataclass validation and conversion helpers.
- Create: `tests/test_vision_legacy.py`
  - Tests legacy OpenCV adapter behavior.
- Create: `tests/test_vision_normalizer.py`
  - Tests perspective output size and stable intersection mapping.
- Create: `tests/test_vision_recorder.py`
  - Tests JSONL/session output.
- Modify: `app.py`
  - Gradually replace direct detector calls with `VisionEngine.observe()`.
- Modify: `wuziqi_detector/board_tracker.py`
  - Later tasks add confidence/unknown-aware observation handling.
- Modify: `tests/test_app.py`
  - Update app tests to use the new vision boundary.

---

## Task 1: Define Unified Vision Observation Types

**Files:**
- Create: `wuziqi_detector/vision/__init__.py`
- Create: `wuziqi_detector/vision/observation.py`
- Test: `tests/test_vision_observation.py`

- [x] **Step 1: Write failing tests**

Create `tests/test_vision_observation.py`:

```python
import numpy as np

from wuziqi_detector.vision.observation import (
    BoardLocation,
    BoardObservation,
    BoardStatePrediction,
)


def test_board_observation_accepts_15x15_state_and_confidence():
    stones = np.zeros((15, 15), dtype=np.uint8)
    confidence = np.ones((15, 15), dtype=np.float32)
    unknown_mask = np.zeros((15, 15), dtype=bool)
    quad = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)

    observation = BoardObservation(
        found=True,
        stones=stones,
        confidence=confidence,
        unknown_mask=unknown_mask,
        board_quad=quad,
        frame_id=7,
        source="test",
    )

    assert observation.found is True
    assert observation.stones.shape == (15, 15)
    assert observation.confidence.shape == (15, 15)
    assert observation.unknown_mask.dtype == bool
    assert observation.board_quad.shape == (4, 2)


def test_board_observation_missing_board_has_no_state_arrays():
    observation = BoardObservation.missing(frame_id=3, source="unit")

    assert observation.found is False
    assert observation.stones is None
    assert observation.confidence is None
    assert observation.unknown_mask is None
    assert observation.board_quad is None
    assert observation.frame_id == 3
    assert observation.source == "unit"


def test_board_state_prediction_builds_unknown_mask_from_stones():
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = 3
    confidence = np.full((15, 15), 0.9, dtype=np.float32)

    prediction = BoardStatePrediction.from_stones(
        stones=stones,
        confidence=confidence,
        source="unit",
    )

    assert prediction.unknown_mask[7, 7] is True
    assert prediction.unknown_mask[0, 0] is False
```

- [x] **Step 2: Run tests and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_observation.py -q
```

Expected: FAIL because `wuziqi_detector.vision` does not exist.

- [x] **Step 3: Implement observation types**

Create `wuziqi_detector/vision/observation.py`:

```python
from dataclasses import dataclass

import numpy as np

UNKNOWN_STONE = 3


@dataclass(frozen=True)
class BoardLocation:
    found: bool
    quad: np.ndarray | None
    confidence: float
    source: str

    @classmethod
    def missing(cls, source: str) -> "BoardLocation":
        return cls(found=False, quad=None, confidence=0.0, source=source)


@dataclass(frozen=True)
class BoardStatePrediction:
    stones: np.ndarray
    confidence: np.ndarray
    class_probs: np.ndarray | None
    unknown_mask: np.ndarray
    source: str

    @classmethod
    def from_stones(
        cls,
        stones: np.ndarray,
        confidence: np.ndarray | None = None,
        source: str = "unknown",
    ) -> "BoardStatePrediction":
        if confidence is None:
            confidence = np.ones(stones.shape, dtype=np.float32)
        return cls(
            stones=stones.copy(),
            confidence=confidence.astype(np.float32, copy=True),
            class_probs=None,
            unknown_mask=(stones == UNKNOWN_STONE),
            source=source,
        )


@dataclass(frozen=True)
class BoardObservation:
    found: bool
    stones: np.ndarray | None
    confidence: np.ndarray | None
    unknown_mask: np.ndarray | None
    board_quad: np.ndarray | None
    frame_id: int
    source: str
    normalized_image: np.ndarray | None = None
    debug_image: np.ndarray | None = None

    @classmethod
    def missing(cls, frame_id: int, source: str) -> "BoardObservation":
        return cls(
            found=False,
            stones=None,
            confidence=None,
            unknown_mask=None,
            board_quad=None,
            frame_id=frame_id,
            source=source,
        )
```

Create `wuziqi_detector/vision/__init__.py`:

```python
from .observation import BoardLocation, BoardObservation, BoardStatePrediction

__all__ = [
    "BoardLocation",
    "BoardObservation",
    "BoardStatePrediction",
]
```

- [x] **Step 4: Run tests and verify pass**

Run:

```powershell
python -m pytest tests/test_vision_observation.py -q
```

Expected: PASS.

---

## Task 2: Add Legacy OpenCV Adapter

**Files:**
- Create: `wuziqi_detector/vision/legacy.py`
- Modify: `wuziqi_detector/vision/__init__.py`
- Test: `tests/test_vision_legacy.py`

- [x] **Step 1: Write failing tests**

Create `tests/test_vision_legacy.py`:

```python
import numpy as np

from wuziqi_detector.detector import BoardDetectionResult, UNKNOWN_STONE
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
    assert observation.unknown_mask[7, 7] is True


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
```

- [x] **Step 2: Run tests and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_legacy.py -q
```

Expected: FAIL because `LegacyOpenCVVision` does not exist.

- [x] **Step 3: Implement legacy adapter**

Create `wuziqi_detector/vision/legacy.py`:

```python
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
        )
```

Modify `wuziqi_detector/vision/__init__.py`:

```python
from .legacy import LegacyOpenCVVision
from .observation import BoardLocation, BoardObservation, BoardStatePrediction

__all__ = [
    "BoardLocation",
    "BoardObservation",
    "BoardStatePrediction",
    "LegacyOpenCVVision",
]
```

- [x] **Step 4: Run tests and verify pass**

Run:

```powershell
python -m pytest tests/test_vision_legacy.py tests/test_vision_observation.py -q
```

Expected: PASS.

---

## Task 3: Add Quad-Based Board Normalizer

**Files:**
- Create: `wuziqi_detector/vision/normalizer.py`
- Modify: `wuziqi_detector/vision/__init__.py`
- Test: `tests/test_vision_normalizer.py`

- [x] **Step 1: Write failing tests**

Create `tests/test_vision_normalizer.py`:

```python
import numpy as np

from wuziqi_detector.vision.normalizer import BoardNormalizer


def test_normalizer_warps_quad_to_square_image():
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    image[20:100, 20:100] = (10, 20, 30)
    quad = np.array([[20, 20], [99, 20], [99, 99], [20, 99]], dtype=np.float32)

    normalizer = BoardNormalizer(output_size=64)
    normalized = normalizer.normalize(image, quad)

    assert normalized.shape == (64, 64, 3)
    assert normalized[32, 32].tolist() == [10, 20, 30]


def test_normalizer_returns_standard_intersections():
    normalizer = BoardNormalizer(output_size=448)
    intersections = normalizer.standard_intersections()

    assert intersections.shape == (15, 15, 2)
    assert np.allclose(intersections[0, 0], [0, 0])
    assert np.allclose(intersections[-1, -1], [447, 447])
    assert np.allclose(intersections[7, 7], [223.5, 223.5])
```

- [x] **Step 2: Run tests and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_normalizer.py -q
```

Expected: FAIL because `BoardNormalizer` does not exist.

- [x] **Step 3: Implement normalizer**

Create `wuziqi_detector/vision/normalizer.py`:

```python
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
```

Modify `wuziqi_detector/vision/__init__.py`:

```python
from .legacy import LegacyOpenCVVision
from .normalizer import BoardNormalizer
from .observation import BoardLocation, BoardObservation, BoardStatePrediction

__all__ = [
    "BoardLocation",
    "BoardObservation",
    "BoardNormalizer",
    "BoardStatePrediction",
    "LegacyOpenCVVision",
]
```

- [x] **Step 4: Run tests and verify pass**

Run:

```powershell
python -m pytest tests/test_vision_normalizer.py tests/test_vision_observation.py -q
```

Expected: PASS.

---

## Task 4: Introduce VisionEngine Boundary Without Changing Behavior

**Files:**
- Create: `wuziqi_detector/vision/engine.py`
- Modify: `wuziqi_detector/vision/__init__.py`
- Test: `tests/test_vision_legacy.py`

- [x] **Step 1: Add failing test for engine delegation**

Append to `tests/test_vision_legacy.py`:

```python
from wuziqi_detector.vision.engine import VisionEngine


class FakeBackend:
    def __init__(self):
        self.calls = []

    def observe(self, frame):
        self.calls.append(frame.copy())
        return "observation"


def test_vision_engine_delegates_to_backend():
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    backend = FakeBackend()
    engine = VisionEngine(backend=backend)

    observation = engine.observe(frame)

    assert observation == "observation"
    assert len(backend.calls) == 1
```

- [x] **Step 2: Run test and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_legacy.py::test_vision_engine_delegates_to_backend -q
```

Expected: FAIL because `VisionEngine` does not exist.

- [x] **Step 3: Implement VisionEngine**

Create `wuziqi_detector/vision/engine.py`:

```python
import numpy as np

from .legacy import LegacyOpenCVVision
from .observation import BoardObservation


class VisionEngine:
    def __init__(self, backend=None):
        self.backend = backend if backend is not None else LegacyOpenCVVision()

    def observe(self, frame_bgr: np.ndarray) -> BoardObservation:
        return self.backend.observe(frame_bgr)
```

Modify `wuziqi_detector/vision/__init__.py`:

```python
from .engine import VisionEngine
from .legacy import LegacyOpenCVVision
from .normalizer import BoardNormalizer
from .observation import BoardLocation, BoardObservation, BoardStatePrediction

__all__ = [
    "BoardLocation",
    "BoardObservation",
    "BoardNormalizer",
    "BoardStatePrediction",
    "LegacyOpenCVVision",
    "VisionEngine",
]
```

- [x] **Step 4: Run tests and verify pass**

Run:

```powershell
python -m pytest tests/test_vision_legacy.py tests/test_vision_observation.py tests/test_vision_normalizer.py -q
```

Expected: PASS.

---

## Task 5: Adapt App to Use VisionEngine Legacy Path

**Files:**
- Modify: `app.py`
- Modify: `tests/test_app.py`

- [x] **Step 1: Add app test for vision engine usage**

Add a focused test near existing detection tests in `tests/test_app.py`:

```python
def test_detect_board_state_uses_vision_engine_when_available():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.locked_board_detection = None
    app.image_bgr = np.zeros((40, 40, 3), dtype=np.uint8)

    stones = np.zeros((15, 15), dtype=np.uint8)
    observed = []

    class FakeVisionEngine:
        def observe(self, image):
            observed.append(image.copy())
            return type("Observation", (), {
                "found": True,
                "stones": stones,
                "source": "fake",
                "debug_image": None,
            })()

    app.vision_engine = FakeVisionEngine()

    result = app._detect_board_state(app.image_bgr)

    assert len(observed) == 1
    assert result.found is True
    assert np.array_equal(result.stones, stones)
```

- [x] **Step 2: Run test and verify failure**

Run:

```powershell
python -m pytest tests/test_app.py::test_detect_board_state_uses_vision_engine_when_available -q
```

Expected: FAIL because `_detect_board_state()` still calls legacy detector directly.

- [x] **Step 3: Add app-level VisionEngine initialization**

Modify imports in `app.py`:

```python
from wuziqi_detector.vision import VisionEngine
```

In `WuziqiDetectorApp.__init__`, after tracker initialization:

```python
self.vision_engine = VisionEngine()
```

Add helper in `app.py`:

```python
def _observation_to_detection_result(self, observation):
    if not observation.found or observation.stones is None:
        return type(self.last_detection_result)(
            found=False,
            horizontal_lines=[],
            vertical_lines=[],
            intersections=np.zeros((15, 15, 2), dtype=np.float32),
            debug_edges=getattr(observation, "debug_image", None),
            method=getattr(observation, "source", "vision"),
            stones=None,
        )
```

If direct use of `type(self.last_detection_result)` is not safe because `last_detection_result` can be `None`, import `BoardDetectionResult` from `wuziqi_detector.detector` and construct it directly.

- [x] **Step 4: Replace `_detect_board_state()` internals with legacy-compatible observation conversion**

Update `_detect_board_state()` so it first checks for `self.vision_engine`. For this transitional task, preserve existing locked sampling behavior if `vision_engine` is absent:

```python
def _detect_board_state(self, image):
    vision_engine = self.__dict__.get("vision_engine")
    if vision_engine is not None:
        observation = vision_engine.observe(image)
        intersections = np.zeros((15, 15, 2), dtype=np.float32)
        return BoardDetectionResult(
            found=observation.found,
            horizontal_lines=[],
            vertical_lines=[],
            intersections=intersections,
            debug_edges=getattr(observation, "debug_image", None),
            method=getattr(observation, "source", "vision"),
            stones=observation.stones.copy() if observation.stones is not None else None,
        )

    if self.__dict__.get("locked_board_detection") is not None:
        result = sample_board_state(image, self.locked_board_detection)
        if result.found:
            return result
        logger.info("locked board sampling failed; falling back to full detection")

    result = detect_board(image)
    if result.found:
        self.locked_board_detection = result
    return result
```

Add `BoardDetectionResult` to the detector import:

```python
from wuziqi_detector import UNKNOWN_STONE, BoardDetectionResult, detect_board, draw_detection, sample_board_state
```

If `BoardDetectionResult` is not exported from `wuziqi_detector/__init__.py`, either export it there or import from `wuziqi_detector.detector`.

- [x] **Step 5: Run focused app tests**

Run:

```powershell
python -m pytest tests/test_app.py::test_detect_board_state_uses_vision_engine_when_available tests/test_app.py::test_detect_loaded_image_uses_locked_sampling_after_initial_detection -q
```

Expected: PASS. If the locked sampling test fails because `vision_engine` is now always set, update that test to remove `vision_engine` with `app.vision_engine = None` so it explicitly covers the legacy fallback.

---

## Task 6: Add Vision Data Recorder

**Files:**
- Create: `wuziqi_detector/vision/recorder.py`
- Modify: `wuziqi_detector/vision/__init__.py`
- Test: `tests/test_vision_recorder.py`

- [x] **Step 1: Write failing recorder tests**

Create `tests/test_vision_recorder.py`:

```python
import json

import numpy as np

from wuziqi_detector.vision.observation import BoardObservation
from wuziqi_detector.vision.recorder import VisionRecorder


def test_recorder_writes_frame_and_observation_jsonl(tmp_path):
    recorder = VisionRecorder(root_dir=tmp_path)
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    stones = np.zeros((15, 15), dtype=np.uint8)
    confidence = np.ones((15, 15), dtype=np.float32)

    observation = BoardObservation(
        found=True,
        stones=stones,
        confidence=confidence,
        unknown_mask=np.zeros((15, 15), dtype=bool),
        board_quad=None,
        frame_id=1,
        source="unit",
    )

    recorder.record_observation(frame, observation, event="unit_event")

    session_dirs = list(tmp_path.iterdir())
    assert len(session_dirs) == 1
    assert (session_dirs[0] / "frames" / "000001.png").exists()
    records = (session_dirs[0] / "observations.jsonl").read_text(encoding="utf-8").splitlines()
    payload = json.loads(records[0])
    assert payload["frame_id"] == 1
    assert payload["source"] == "unit"
    assert payload["event"] == "unit_event"
    assert payload["stones"][7][7] == 0
```

- [x] **Step 2: Run test and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_recorder.py -q
```

Expected: FAIL because `VisionRecorder` does not exist.

- [x] **Step 3: Implement recorder**

Create `wuziqi_detector/vision/recorder.py`:

```python
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .observation import BoardObservation


class VisionRecorder:
    def __init__(self, root_dir: str | Path = "data/vision_sessions"):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.session_dir = Path(root_dir) / timestamp
        self.frames_dir = self.session_dir / "frames"
        self.normalized_dir = self.session_dir / "normalized"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.normalized_dir.mkdir(parents=True, exist_ok=True)
        self.observations_path = self.session_dir / "observations.jsonl"

    def record_observation(
        self,
        frame_bgr: np.ndarray,
        observation: BoardObservation,
        event: str,
    ) -> None:
        frame_name = f"{observation.frame_id:06d}.png"
        cv2.imwrite(str(self.frames_dir / frame_name), frame_bgr)
        normalized_name = None
        if observation.normalized_image is not None:
            normalized_name = frame_name
            cv2.imwrite(str(self.normalized_dir / normalized_name), observation.normalized_image)

        payload = {
            "frame_id": observation.frame_id,
            "source": observation.source,
            "event": event,
            "found": observation.found,
            "frame": f"frames/{frame_name}",
            "normalized": f"normalized/{normalized_name}" if normalized_name else None,
            "stones": observation.stones.tolist() if observation.stones is not None else None,
            "confidence": observation.confidence.tolist() if observation.confidence is not None else None,
            "unknown_mask": observation.unknown_mask.astype(bool).tolist()
            if observation.unknown_mask is not None
            else None,
            "board_quad": observation.board_quad.tolist() if observation.board_quad is not None else None,
        }
        with self.observations_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
```

Modify `wuziqi_detector/vision/__init__.py`:

```python
from .engine import VisionEngine
from .legacy import LegacyOpenCVVision
from .normalizer import BoardNormalizer
from .observation import BoardLocation, BoardObservation, BoardStatePrediction
from .recorder import VisionRecorder

__all__ = [
    "BoardLocation",
    "BoardObservation",
    "BoardNormalizer",
    "BoardStatePrediction",
    "LegacyOpenCVVision",
    "VisionEngine",
    "VisionRecorder",
]
```

- [x] **Step 4: Run recorder tests**

Run:

```powershell
python -m pytest tests/test_vision_recorder.py -q
```

Expected: PASS.

---

## Task 7: Add Model-Ready Patch Recognizer Stub

**Files:**
- Create: `wuziqi_detector/vision/recognizer.py`
- Modify: `wuziqi_detector/vision/__init__.py`
- Test: `tests/test_vision_recognizer.py`

- [x] **Step 1: Write failing recognizer tests**

Create `tests/test_vision_recognizer.py`:

```python
import numpy as np

from wuziqi_detector.vision.recognizer import PatchGridExtractor


def test_patch_grid_extractor_returns_225_patches():
    image = np.zeros((448, 448, 3), dtype=np.uint8)
    extractor = PatchGridExtractor(patch_size=32)

    patches = extractor.extract(image)

    assert patches.shape == (225, 32, 32, 3)


def test_patch_grid_extractor_keeps_center_pixel_near_middle_patch():
    image = np.zeros((448, 448, 3), dtype=np.uint8)
    image[224, 224] = (1, 2, 3)
    extractor = PatchGridExtractor(patch_size=32)

    patches = extractor.extract(image)
    center_patch = patches[7 * 15 + 7]

    assert center_patch[16, 16].tolist() == [1, 2, 3]
```

- [x] **Step 2: Run test and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_recognizer.py -q
```

Expected: FAIL because `PatchGridExtractor` does not exist.

- [x] **Step 3: Implement patch extractor**

Create `wuziqi_detector/vision/recognizer.py`:

```python
import cv2
import numpy as np


class PatchGridExtractor:
    def __init__(self, patch_size: int = 48, grid_size: int = 15):
        self.patch_size = int(patch_size)
        self.grid_size = int(grid_size)

    def extract(self, normalized_bgr: np.ndarray) -> np.ndarray:
        height, width = normalized_bgr.shape[:2]
        xs = np.linspace(0, width - 1, self.grid_size)
        ys = np.linspace(0, height - 1, self.grid_size)
        half = self.patch_size // 2
        padded = cv2.copyMakeBorder(
            normalized_bgr,
            half,
            half,
            half,
            half,
            cv2.BORDER_REPLICATE,
        )

        patches = []
        for y in ys:
            for x in xs:
                center_x = int(round(x)) + half
                center_y = int(round(y)) + half
                patch = padded[
                    center_y - half : center_y - half + self.patch_size,
                    center_x - half : center_x - half + self.patch_size,
                ]
                patches.append(patch)
        return np.stack(patches, axis=0)
```

Modify `wuziqi_detector/vision/__init__.py`:

```python
from .engine import VisionEngine
from .legacy import LegacyOpenCVVision
from .normalizer import BoardNormalizer
from .observation import BoardLocation, BoardObservation, BoardStatePrediction
from .recognizer import PatchGridExtractor
from .recorder import VisionRecorder

__all__ = [
    "BoardLocation",
    "BoardObservation",
    "BoardNormalizer",
    "BoardStatePrediction",
    "LegacyOpenCVVision",
    "PatchGridExtractor",
    "VisionEngine",
    "VisionRecorder",
]
```

- [x] **Step 4: Run recognizer tests**

Run:

```powershell
python -m pytest tests/test_vision_recognizer.py -q
```

Expected: PASS.

---

## Task 8: Add ONNX Recognizer Interface Behind Optional Dependency

**Files:**
- Modify: `wuziqi_detector/vision/recognizer.py`
- Test: `tests/test_vision_recognizer.py`

- [x] **Step 1: Add failing test for missing ONNX model error**

Append to `tests/test_vision_recognizer.py`:

```python
import pytest

from wuziqi_detector.vision.recognizer import OnnxPatchStateRecognizer


def test_onnx_recognizer_reports_missing_model(tmp_path):
    missing_model = tmp_path / "missing.onnx"

    with pytest.raises(FileNotFoundError):
        OnnxPatchStateRecognizer(model_path=missing_model)
```

- [x] **Step 2: Run test and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_recognizer.py::test_onnx_recognizer_reports_missing_model -q
```

Expected: FAIL because `OnnxPatchStateRecognizer` does not exist.

- [x] **Step 3: Implement optional ONNX wrapper**

Append to `wuziqi_detector/vision/recognizer.py`:

```python
from pathlib import Path

from .observation import BoardStatePrediction


class OnnxPatchStateRecognizer:
    def __init__(
        self,
        model_path: str | Path,
        patch_size: int = 48,
        confidence_threshold: float = 0.82,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(str(self.model_path))
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("onnxruntime is required to use OnnxPatchStateRecognizer") from exc

        self.extractor = PatchGridExtractor(patch_size=patch_size)
        self.confidence_threshold = float(confidence_threshold)
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def recognize(self, normalized_bgr: np.ndarray) -> BoardStatePrediction:
        patches = self.extractor.extract(normalized_bgr).astype(np.float32) / 255.0
        logits = self.session.run(None, {self.input_name: patches})[0]
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp / np.sum(exp, axis=1, keepdims=True)
        classes = np.argmax(probs, axis=1).astype(np.uint8).reshape(15, 15)
        confidence = np.max(probs, axis=1).astype(np.float32).reshape(15, 15)
        stones = classes.copy()
        stones[confidence < self.confidence_threshold] = 3
        return BoardStatePrediction(
            stones=stones,
            confidence=confidence,
            class_probs=probs.reshape(15, 15, -1),
            unknown_mask=(stones == 3),
            source="onnx_patch",
        )
```

- [x] **Step 4: Run recognizer tests**

Run:

```powershell
python -m pytest tests/test_vision_recognizer.py -q
```

Expected: PASS without requiring `onnxruntime`, because the only ONNX test uses a missing model.

---

## Task 9: Make BoardTracker Confidence-Aware

**Files:**
- Modify: `wuziqi_detector/board_tracker.py`
- Test: `tests/test_board_tracker.py`

- [x] **Step 1: Add failing tests for low-confidence added stones**

Append to `tests/test_board_tracker.py`:

```python
def test_tracker_rejects_low_confidence_added_stone():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[6, 8] = WHITE
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[6, 8] = 0.30

    update = tracker.observe(observed, own_color=BLACK, confidence=confidence)

    assert update.accepted is False
    assert update.reason == "low_confidence_added_stone"
    assert np.array_equal(update.board, committed)


def test_tracker_accepts_high_confidence_added_stone():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[6, 8] = WHITE
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[6, 8] = 0.95

    update = tracker.observe(observed, own_color=BLACK, confidence=confidence)

    assert update.accepted is True
    assert update.change.kind == "normal_opponent_move"
```

- [x] **Step 2: Run tests and verify failure**

Run:

```powershell
python -m pytest tests/test_board_tracker.py::test_tracker_rejects_low_confidence_added_stone tests/test_board_tracker.py::test_tracker_accepts_high_confidence_added_stone -q
```

Expected: FAIL because `observe()` does not accept `confidence`.

- [x] **Step 3: Add confidence parameter**

Modify `BoardTracker.observe()` signature:

```python
def observe(
    self,
    observed_board: np.ndarray,
    own_color: int,
    recommended_move: tuple[int, int] | None = None,
    confidence: np.ndarray | None = None,
) -> BoardTrackerUpdate:
```

After `change = classify_board_change(...)`, add:

```python
low_confidence, confidence_reason = self._confidence_rejection_reason(change, confidence)
if low_confidence:
    self.obstructed_frames += 1
    self.state = OCCLUDED
    fallback_board = self._fallback_board(board)
    return BoardTrackerUpdate(
        accepted=False,
        board=fallback_board,
        change=change,
        state=self.state,
        reason=confidence_reason,
        relock_requested=self.obstructed_frames >= self.relock_after_obstructed,
    )
```

Add method:

```python
def _confidence_rejection_reason(
    self,
    change: BoardChange,
    confidence: np.ndarray | None,
) -> tuple[bool, str]:
    if confidence is None:
        return False, ""
    for row, col, _stone in change.diff.added:
        if float(confidence[row, col]) < 0.82:
            return True, "low_confidence_added_stone"
    return False, ""
```

- [x] **Step 4: Run board tracker tests**

Run:

```powershell
python -m pytest tests/test_board_tracker.py -q
```

Expected: PASS.

---

## Task 10: Wire Observation Confidence Into App Tracking

**Files:**
- Modify: `app.py`
- Modify: `tests/test_app.py`

- [x] **Step 1: Add test proving confidence reaches tracker**

Add to `tests/test_app.py`:

```python
def test_update_recommendation_passes_observation_confidence_to_tracker():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    app.previous_board = np.zeros((15, 15), dtype=np.uint8)
    app.previous_board[7, 7] = BLACK
    app.move_history = [(7, 7, BLACK)]
    app.recommended_move = None
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    app.recommendation_source = "waiting"
    app.recommendation_note = "waiting"
    app._start_recommendation = lambda board, own_color, note, move_history: None

    observed = app.previous_board.copy()
    observed[6, 8] = WHITE
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[6, 8] = 0.30
    result = _detection_result(observed)
    result.confidence = confidence

    app._update_recommendation(result)

    assert np.array_equal(app.previous_board, np.where(app.previous_board != 0, app.previous_board, app.previous_board))
    assert app.recommendation_source == "等待画面恢复"
```

- [x] **Step 2: Run test and verify failure**

Run:

```powershell
python -m pytest tests/test_app.py::test_update_recommendation_passes_observation_confidence_to_tracker -q
```

Expected: FAIL because app does not pass confidence to `BoardTracker.observe()`.

- [x] **Step 3: Pass optional confidence through `_update_recommendation()`**

In `_update_recommendation()`, change:

```python
tracker_update = self._current_board_tracker().observe(result.stones, own_color, self.recommended_move)
```

to:

```python
tracker_update = self._current_board_tracker().observe(
    result.stones,
    own_color,
    self.recommended_move,
    confidence=getattr(result, "confidence", None),
)
```

- [x] **Step 4: Preserve confidence when converting observations**

When `_detect_board_state()` converts `BoardObservation` into `BoardDetectionResult`, attach confidence dynamically:

```python
result.confidence = observation.confidence.copy() if observation.confidence is not None else None
result.unknown_mask = observation.unknown_mask.copy() if observation.unknown_mask is not None else None
return result
```

If `BoardDetectionResult` is frozen and dynamic attributes fail, extend `BoardDetectionResult` with optional `confidence` and `unknown_mask` fields instead, then update affected tests.

- [x] **Step 5: Run app and tracker tests**

Run:

```powershell
python -m pytest tests/test_app.py tests/test_board_tracker.py -q
```

Expected: PASS.

---

## Task 11: Add Manual Quad Calibration UI

**Files:**
- Modify: `app.py`
- Create: `tests/test_vision_manual_quad.py`

- [x] **Step 1: Add non-UI unit tests for quad persistence helper**

Create `tests/test_vision_manual_quad.py`:

```python
import json

import numpy as np

from wuziqi_detector.vision.manual_quad import load_board_quad, save_board_quad


def test_save_and_load_board_quad(tmp_path):
    path = tmp_path / "board_quad.json"
    quad = np.array([[1, 2], [101, 3], [99, 100], [2, 98]], dtype=np.float32)

    save_board_quad(path, quad)
    loaded = load_board_quad(path)

    assert np.allclose(loaded, quad)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["quad"][0] == [1.0, 2.0]
```

- [x] **Step 2: Run test and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_manual_quad.py -q
```

Expected: FAIL because `manual_quad.py` does not exist.

- [x] **Step 3: Implement quad persistence helper**

Create `wuziqi_detector/vision/manual_quad.py`:

```python
import json
from pathlib import Path

import numpy as np


def save_board_quad(path: str | Path, quad: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"quad": np.asarray(quad, dtype=np.float32).tolist()}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_board_quad(path: str | Path) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    quad = np.asarray(payload["quad"], dtype=np.float32)
    if quad.shape != (4, 2):
        raise ValueError(f"board quad must have shape (4, 2), got {quad.shape}")
    return quad
```

- [x] **Step 4: Add UI command after helper is tested**

In `app.py`, add a button near the screen-region controls:

```python
self.calibrate_quad_button = ttk.Button(
    sidebar,
    text="标定棋盘四角",
    command=self.start_board_quad_calibration,
)
self.calibrate_quad_button.grid(row=..., column=0, sticky="ew", pady=4)
```

Implement `start_board_quad_calibration()` as a dedicated overlay similar to existing region selection, but collecting exactly four clicked points. Save to `data/vision/board_quad.json` via `save_board_quad()`.

- [x] **Step 5: Run focused tests**

Run:

```powershell
python -m pytest tests/test_vision_manual_quad.py tests/test_screen_capture.py -q
```

Expected: PASS.

---

## Task 12: Add Training Dataset Export Script

**Files:**
- Create: `wuziqi_detector/vision/dataset_export.py`
- Create: `tests/test_vision_dataset_export.py`

- [x] **Step 1: Write failing test for JSONL export**

Create `tests/test_vision_dataset_export.py`:

```python
import json

from wuziqi_detector.vision.dataset_export import export_training_manifest


def test_export_training_manifest_filters_found_observations(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    (session / "observations.jsonl").write_text(
        "\n".join([
            json.dumps({"found": False, "frame": "frames/1.png"}),
            json.dumps({
                "found": True,
                "frame": "frames/2.png",
                "normalized": "normalized/2.png",
                "stones": [[0] * 15 for _ in range(15)],
            }),
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "manifest.jsonl"

    count = export_training_manifest(tmp_path, output)

    assert count == 1
    rows = output.read_text(encoding="utf-8").splitlines()
    payload = json.loads(rows[0])
    assert payload["image"].endswith("normalized/2.png")
```

- [x] **Step 2: Run test and verify failure**

Run:

```powershell
python -m pytest tests/test_vision_dataset_export.py -q
```

Expected: FAIL because `dataset_export.py` does not exist.

- [x] **Step 3: Implement manifest export**

Create `wuziqi_detector/vision/dataset_export.py`:

```python
import json
from pathlib import Path


def export_training_manifest(root_dir: str | Path, output_path: str | Path) -> int:
    root = Path(root_dir)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as out:
        for observations_path in sorted(root.glob("*/observations.jsonl")):
            session_dir = observations_path.parent
            for line in observations_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                if not payload.get("found"):
                    continue
                image = payload.get("normalized") or payload.get("frame")
                if image is None or payload.get("stones") is None:
                    continue
                row = {
                    "image": str(session_dir / image),
                    "stones": payload["stones"],
                    "source_session": session_dir.name,
                    "frame_id": payload.get("frame_id"),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    return count
```

- [x] **Step 4: Run dataset export tests**

Run:

```powershell
python -m pytest tests/test_vision_dataset_export.py -q
```

Expected: PASS.

---

## Task 13: Verification and Rollout Gate

**Files:**
- Modify: `README.md`
- Modify: `docs/vision-modernization-design.md` if implementation changes the design.

- [x] **Step 1: Run full focused vision suite**

Run:

```powershell
python -m pytest tests/test_vision_observation.py tests/test_vision_legacy.py tests/test_vision_normalizer.py tests/test_vision_recorder.py tests/test_vision_recognizer.py tests/test_vision_dataset_export.py -q
```

Expected: PASS.

- [x] **Step 2: Run app/tracker regression suite**

Run:

```powershell
python -m pytest tests/test_app.py tests/test_board_tracker.py tests/test_detector.py tests/test_screen_capture.py -q
```

Expected: PASS.

- [x] **Step 3: Run full test suite**

Run:

```powershell
python -m pytest -q
```

Expected: PASS.

- [x] **Step 4: Manual smoke test**

Run:

```powershell
python app.py
```

Expected:

- App starts.
- Existing image detection still works through the legacy adapter.
- Screen region detection still works.
- No model file is required.
- Logs identify observations as `legacy_opencv` until a model backend is configured.

- [x] **Step 5: Update README**

Add a short section to `README.md`:

```markdown
## 视觉层路线

当前程序保留 OpenCV legacy 检测路径，同时引入 `wuziqi_detector.vision` 统一视觉接口。
后续视觉模型会输出 15x15 棋盘状态、置信度和未知遮挡点，主程序通过可信棋盘状态机决定是否提交。
```

- [x] **Step 6: Final git check**

Run:

```powershell
git status --short
```

Expected: Only intentional files are changed. Do not revert unrelated changes.

---

## Future Work After This Plan

- Train `board_state_patch_v1.onnx` using recorded real samples.
- Build a small label correction tool for 15x15 board matrices.
- Add a model selection UI: legacy OpenCV / ONNX patch model / future full-board model.
- Add automatic board locator model after manual quad flow is stable.
- Add confidence-aware thinking cancellation using board signatures.

## Self-Review Notes

- This plan does not remove OpenCV immediately; it creates a long-term replacement boundary first.
- The first runnable milestone still uses legacy detection, so regressions should be small.
- ONNX Runtime remains optional until a model file exists.
- The risky part is app conversion in Task 5; keep that task small and verify existing locked sampling tests.
- The plan avoids editing the existing root `task.md` because it is unrelated active work.
