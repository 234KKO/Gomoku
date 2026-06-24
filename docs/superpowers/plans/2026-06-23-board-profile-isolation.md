# Board Profile Isolation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split WeChat Mini Program 1, WeChat Mini Program 2, and QQ into independent board profiles so quad calibration, thresholds, and detection tuning do not leak across platforms.

**Architecture:** Keep the existing OpenCV/ONNX vision stack, but move board-specific state into `BoardProfile` objects stored under `data/vision/profiles/<profile_name>/`. Each profile owns its quad file and tuning parameters. The app chooses a profile explicitly, calibration writes back to that profile only, and the default profile preserves current behavior for backward compatibility.

**Tech Stack:** Python, pytest, OpenCV, numpy, Tkinter

---

### Task 1: Add a real board-profile loader

**Files:**
- Create: `wuziqi_detector/vision/profile.py`
- Create: `data/vision/profiles/wechat_small_program_1/profile.json`
- Create: `data/vision/profiles/wechat_small_program_1/board_quad.json`
- Create: `data/vision/profiles/wechat_small_program_2/profile.json`
- Create: `data/vision/profiles/wechat_small_program_2/board_quad.json`
- Create: `data/vision/profiles/qq_platform/profile.json`
- Create: `data/vision/profiles/qq_platform/board_quad.json`
- Modify: `wuziqi_detector/vision/__init__.py`
- Test: `tests/test_vision_profile.py`

- [ ] **Step 1: Write the failing test**

```python
import json
from pathlib import Path

from wuziqi_detector.vision.profile import BoardProfile, get_board_profile, list_board_profiles


def test_list_board_profiles_returns_all_profiles():
    assert list_board_profiles() == [
        "qq_platform",
        "wechat_small_program_1",
        "wechat_small_program_2",
    ]


def test_get_board_profile_loads_from_env_dir(tmp_path, monkeypatch):
    profiles_dir = tmp_path / "profiles"
    qq_dir = profiles_dir / "qq_platform"
    qq_dir.mkdir(parents=True)
    (qq_dir / "profile.json").write_text(
        json.dumps(
            {
                "name": "qq_platform",
                "display_name": "QQ Platform",
                "board_quad_file": "board_quad.json",
                "grid_size": 15,
                "patch_radius_ratio": 0.36,
                "black_dark_ratio_threshold": 0.42,
                "black_mean_threshold": 125.0,
                "white_bright_ratio_threshold": 0.50,
                "white_mean_threshold": 212.0,
                "obstruction_saturation": 130,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (qq_dir / "board_quad.json").write_text(
        json.dumps({"quad": [[45.0, 42.0], [1033.0, 42.0], [1033.0, 1030.0], [45.0, 1030.0]]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("WUZIQI_BOARD_PROFILES_DIR", str(profiles_dir))

    profile = get_board_profile("qq_platform")

    assert isinstance(profile, BoardProfile)
    assert profile.name == "qq_platform"
    assert profile.display_name == "QQ Platform"
    assert profile.board_quad_path == qq_dir / "board_quad.json"
    assert profile.white_bright_ratio_threshold == 0.50
    assert profile.white_mean_threshold == 212.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vision_profile.py -v`
Expected: FAIL because `wuziqi_detector.vision.profile` and profile files do not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
from dataclasses import dataclass
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOARD_PROFILES_DIR = PROJECT_ROOT / "data" / "vision" / "profiles"


@dataclass(frozen=True)
class BoardProfile:
    name: str
    display_name: str
    board_quad_path: Path
    grid_size: int = 15
    patch_radius_ratio: float = 0.34
    black_dark_ratio_threshold: float = 0.42
    black_mean_threshold: float = 125.0
    white_bright_ratio_threshold: float = 0.55
    white_mean_threshold: float = 215.0
    obstruction_saturation: int = 130


def _profiles_dir() -> Path:
    return Path(os.environ.get("WUZIQI_BOARD_PROFILES_DIR", DEFAULT_BOARD_PROFILES_DIR))


def list_board_profiles() -> list[str]:
    root = _profiles_dir()
    if not root.exists():
        return []
    return sorted(
        item.name
        for item in root.iterdir()
        if item.is_dir() and (item / "profile.json").exists()
    )


def get_board_profile(name: str) -> BoardProfile:
    profile_dir = _profiles_dir() / name
    payload = json.loads((profile_dir / "profile.json").read_text(encoding="utf-8"))
    return BoardProfile(
        name=payload["name"],
        display_name=payload["display_name"],
        board_quad_path=profile_dir / payload.get("board_quad_file", "board_quad.json"),
        grid_size=int(payload.get("grid_size", 15)),
        patch_radius_ratio=float(payload.get("patch_radius_ratio", 0.34)),
        black_dark_ratio_threshold=float(payload.get("black_dark_ratio_threshold", 0.42)),
        black_mean_threshold=float(payload.get("black_mean_threshold", 125.0)),
        white_bright_ratio_threshold=float(payload.get("white_bright_ratio_threshold", 0.55)),
        white_mean_threshold=float(payload.get("white_mean_threshold", 215.0)),
        obstruction_saturation=int(payload.get("obstruction_saturation", 130)),
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_vision_profile.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add wuziqi_detector/vision/profile.py wuziqi_detector/vision/__init__.py data/vision/profiles tests/test_vision_profile.py
git commit -m "feat: add isolated board profiles"
```

### Task 2: Thread board profiles through the vision stack

**Files:**
- Modify: `wuziqi_detector/detector.py`
- Modify: `wuziqi_detector/vision/calibrated_rule.py`
- Modify: `wuziqi_detector/vision/legacy.py`
- Modify: `wuziqi_detector/vision/onnx_backend.py`
- Modify: `wuziqi_detector/vision/engine.py`
- Test: `tests/test_detector.py`
- Test: `tests/test_vision_calibrated_rule.py`
- Test: `tests/test_vision_legacy.py`
- Test: `tests/test_vision_onnx_backend.py`

- [ ] **Step 1: Write the failing test**

```python
import cv2

from wuziqi_detector.detector import detect_board
from wuziqi_detector.vision.profile import get_board_profile


def test_wechat_profile_1_keeps_current_counts():
    image = cv2.imread(r"img/image copy.png")
    assert image is not None

    result = detect_board(image, profile=get_board_profile("wechat_small_program_1"))

    assert result.found is True
    assert result.intersections.shape == (15, 15, 2)
    assert int((result.stones == 1).sum()) == 2
    assert int((result.stones == 2).sum()) == 2


def test_wechat_profile_2_keeps_current_counts():
    image = cv2.imread(r"img/image copy 2.png")
    assert image is not None

    result = detect_board(image, profile=get_board_profile("wechat_small_program_2"))

    assert result.found is True
    assert result.intersections.shape == (15, 15, 2)
    assert int((result.stones == 1).sum()) == 1
    assert int((result.stones == 2).sum()) == 1


def test_qq_profile_finds_more_white_stones_on_qq_board():
    image = cv2.imread(r"img/image copy 5.png")
    assert image is not None

    result = detect_board(image, profile=get_board_profile("qq_platform"))

    assert result.found is True
    assert result.intersections.shape == (15, 15, 2)
    assert int((result.stones == 2).sum()) >= 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_detector.py::test_wechat_profile_1_keeps_current_counts -v`
Expected: FAIL because `detect_board` still has no `profile` argument.

- [ ] **Step 3: Write minimal implementation**

```python
from wuziqi_detector.vision.profile import BoardProfile, get_board_profile


def detect_board(
    image: np.ndarray,
    profile: BoardProfile | None = None,
    grid_size: int | None = None,
) -> BoardDetectionResult:
    profile = profile or get_board_profile("wechat_small_program_1")
    grid_size = profile.grid_size if grid_size is None else grid_size
    if image is None or image.size == 0:
        return BoardDetectionResult(False, [], [], np.empty((0, 0, 2), dtype=np.float32), method="empty")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    horizontal_lines, vertical_lines = _detect_by_projection(gray, grid_size)
    debug_edges = None
    method = "projection"

    if len(horizontal_lines) != grid_size or len(vertical_lines) != grid_size:
        horizontal_lines, vertical_lines, debug_edges = _detect_by_hough(gray, grid_size)
        method = "hough"

    if len(horizontal_lines) != grid_size or len(vertical_lines) != grid_size:
        return BoardDetectionResult(
            False,
            horizontal_lines,
            vertical_lines,
            np.empty((0, 0, 2), dtype=np.float32),
            debug_edges,
            method,
        )

    intersections = _intersections(horizontal_lines, vertical_lines)
    stones = _detect_stones(image, intersections, horizontal_lines, vertical_lines, profile)
    return BoardDetectionResult(True, horizontal_lines, vertical_lines, intersections, debug_edges, method, stones)
```

```python
def _classify_stone(gray_roi: np.ndarray, circle_mask: np.ndarray, profile: BoardProfile) -> int:
    pixels = gray_roi[circle_mask > 0]
    if pixels.size == 0:
        return 0

    dark_ratio = float(np.mean(pixels < 85))
    bright_ratio = float(np.mean(pixels > 225))
    mean_value = float(np.mean(pixels))

    if dark_ratio > profile.black_dark_ratio_threshold and mean_value < profile.black_mean_threshold:
        return 1
    if bright_ratio > profile.white_bright_ratio_threshold and dark_ratio < 0.20 and mean_value > profile.white_mean_threshold:
        return 2
    return 0
```

```python
class GridRuleSampler:
    def __init__(self, profile: BoardProfile) -> None:
        self.profile = profile
        self.grid_size = profile.grid_size

    def sample(self, normalized_bgr: np.ndarray) -> BoardStatePrediction:
        stones = np.full((self.grid_size, self.grid_size), EMPTY, dtype=np.uint8)
        confidence = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        height, width = normalized_bgr.shape[:2]
        gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
        xs = np.linspace(0, width - 1, self.grid_size)
        ys = np.linspace(0, height - 1, self.grid_size)
        step = min(width, height) / max(1, self.grid_size - 1)
        radius = max(5, int(round(step * self.profile.patch_radius_ratio)))

        for row, y in enumerate(ys):
            for col, x in enumerate(xs):
                evidence = self._cell_evidence(normalized_bgr, gray, x=x, y=y, radius=radius)
                stone, cell_confidence = evidence.to_stone(self.profile)
                stones[row, col] = stone
                confidence[row, col] = np.float32(cell_confidence)

        return BoardStatePrediction(
            stones=stones,
            confidence=confidence,
            class_probs=None,
            unknown_mask=(stones == UNKNOWN),
            source="calibrated_rule",
        )
```

```python
def create_default_backend(
    model_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
    profile: BoardProfile | None = None,
    use_onnx: bool | None = None,
    onnx_backend_factory=OnnxPatchVision,
    calibrated_backend_factory=CalibratedRuleVision,
    legacy_backend_factory=LegacyOpenCVVision,
):
    profile = profile or get_board_profile("wechat_small_program_1")
    model_path = Path(model_path)
    if use_onnx is None:
        use_onnx = onnx_vision_enabled()
    if use_onnx and model_path.exists() and profile.board_quad_path.exists():
        return onnx_backend_factory(model_path, profile)
    if profile.board_quad_path.exists():
        return calibrated_backend_factory(profile)
    return legacy_backend_factory(profile)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_detector.py tests/test_vision_calibrated_rule.py tests/test_vision_legacy.py tests/test_vision_onnx_backend.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add wuziqi_detector/detector.py wuziqi_detector/vision/calibrated_rule.py wuziqi_detector/vision/legacy.py wuziqi_detector/vision/onnx_backend.py wuziqi_detector/vision/engine.py tests/test_detector.py tests/test_vision_calibrated_rule.py tests/test_vision_legacy.py tests/test_vision_onnx_backend.py
git commit -m "feat: thread board profiles through vision stack"
```

### Task 3: Make app calibration profile-aware

**Files:**
- Modify: `app.py`
- Modify: `wuziqi_detector/vision/manual_quad.py`
- Test: `tests/test_app.py`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np

from wuziqi_detector.vision.manual_quad import save_board_quad_for_profile
from wuziqi_detector.vision.profile import get_board_profile


def test_save_board_quad_for_profile_writes_to_selected_profile(tmp_path, monkeypatch):
    profiles_dir = tmp_path / "profiles"
    qq_dir = profiles_dir / "qq_platform"
    qq_dir.mkdir(parents=True)
    (qq_dir / "profile.json").write_text(
        '{"name":"qq_platform","display_name":"QQ Platform","board_quad_file":"board_quad.json"}',
        encoding="utf-8",
    )
    monkeypatch.setenv("WUZIQI_BOARD_PROFILES_DIR", str(profiles_dir))
    profile = get_board_profile("qq_platform")

    quad = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float32)
    save_board_quad_for_profile(profile, quad)

    assert (qq_dir / "board_quad.json").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_app.py::test_save_board_quad_for_profile_writes_to_selected_profile -v`
Expected: FAIL because the helper does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
def save_board_quad_for_profile(profile: BoardProfile, screen_points: np.ndarray, scaled_rect: tuple[int, int, int, int] | None = None) -> np.ndarray:
    quad = np.asarray(screen_points, dtype=np.float32)
    if scaled_rect is not None:
        left, top, _right, _bottom = scaled_rect
        quad = quad - np.array([left, top], dtype=np.float32)
    save_board_quad(profile.board_quad_path, quad)
    return quad
```

```python
def __init__(self):
    self.board_profile_var = tk.StringVar(value="wechat_small_program_1")
    self.board_profile_box = ttk.Combobox(
        sidebar,
        textvariable=self.board_profile_var,
        values=list_board_profiles(),
        state="readonly",
        width=22,
    )
    self.board_profile_box.bind("<<ComboboxSelected>>", lambda _event: self._on_board_profile_changed())
    self.current_board_profile = get_board_profile(self.board_profile_var.get())
    self.vision_engine = VisionEngine(profile=self.current_board_profile)
```

```python
def save_board_quad_calibration(self, screen_points):
    self.deiconify()
    self.lift()
    scaled_rect = self.__dict__.get("last_capture_scaled_rect")
    quad = save_board_quad_for_profile(self.current_board_profile, screen_points, scaled_rect=scaled_rect)
    self.vision_engine = VisionEngine(profile=self.current_board_profile)
    self.locked_board_detection = None
    self.last_detection_result = None
    self.last_state_detection_result = None
    logger.info("saved quad for profile=%s path=%s quad=%s", self.current_board_profile.name, self.current_board_profile.board_quad_path, quad.tolist())
```

```python
def _on_board_profile_changed(self):
    self.current_board_profile = get_board_profile(self.board_profile_var.get())
    self.vision_engine = VisionEngine(profile=self.current_board_profile)
    self.locked_board_detection = None
    self.last_detection_result = None
    self.last_state_detection_result = None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_app.py::test_save_board_quad_for_profile_writes_to_selected_profile -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app.py wuziqi_detector/vision/manual_quad.py tests/test_app.py
git commit -m "feat: make calibration profile-aware"
```

### Task 4: Seed separate profile data and lock QQ tuning

**Files:**
- Modify: `data/vision/profiles/wechat_small_program_1/profile.json`
- Modify: `data/vision/profiles/wechat_small_program_1/board_quad.json`
- Modify: `data/vision/profiles/wechat_small_program_2/profile.json`
- Modify: `data/vision/profiles/wechat_small_program_2/board_quad.json`
- Modify: `data/vision/profiles/qq_platform/profile.json`
- Modify: `data/vision/profiles/qq_platform/board_quad.json`
- Modify: `tests/test_detector.py`

- [ ] **Step 1: Write the failing test**

```python
import cv2

from wuziqi_detector.detector import detect_board
from wuziqi_detector.vision.profile import get_board_profile


def test_wechat_profile_1_still_detects_its_original_board():
    image = cv2.imread(r"img/image copy.png")
    assert image is not None

    result = detect_board(image, profile=get_board_profile("wechat_small_program_1"))

    assert result.found is True
    assert int((result.stones == 1).sum()) == 2
    assert int((result.stones == 2).sum()) == 2


def test_wechat_profile_2_still_detects_its_original_board():
    image = cv2.imread(r"img/image copy 2.png")
    assert image is not None

    result = detect_board(image, profile=get_board_profile("wechat_small_program_2"))

    assert result.found is True
    assert int((result.stones == 1).sum()) == 1
    assert int((result.stones == 2).sum()) == 1


def test_qq_profile_detects_the_missing_white_stones():
    image = cv2.imread(r"img/image copy 5.png")
    assert image is not None

    result = detect_board(image, profile=get_board_profile("qq_platform"))

    assert result.found is True
    assert int((result.stones == 2).sum()) >= 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_detector.py::test_qq_profile_detects_the_missing_white_stones -v`
Expected: FAIL with current shared tuning.

- [ ] **Step 3: Write minimal implementation**

```json
{
  "name": "qq_platform",
  "display_name": "QQ Platform",
  "board_quad_file": "board_quad.json",
  "grid_size": 15,
  "patch_radius_ratio": 0.36,
  "black_dark_ratio_threshold": 0.42,
  "black_mean_threshold": 125.0,
  "white_bright_ratio_threshold": 0.50,
  "white_mean_threshold": 212.0,
  "obstruction_saturation": 130
}
```

```json
{
  "quad": [[45.0, 42.0], [1033.0, 42.0], [1033.0, 1030.0], [45.0, 1030.0]]
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_detector.py tests/test_vision_calibrated_rule.py -v`
Expected: PASS, while the WeChat profile tests keep their current counts.

- [ ] **Step 5: Commit**

```bash
git add data/vision/profiles tests/test_detector.py
git commit -m "fix: isolate qq board tuning"
```

### Task 5: Update training and smoke tools to accept profiles

**Files:**
- Modify: `wuziqi_detector/vision/smoke_onnx.py`
- Modify: `wuziqi_detector/vision/train_patch_model.py`
- Modify: `wuziqi_detector/vision/__init__.py`
- Test: `tests/test_vision_onnx_backend.py`
- Test: `tests/test_vision_train_patch_model.py`

- [ ] **Step 1: Write the failing test**

```python
from wuziqi_detector.vision.engine import create_default_backend
from wuziqi_detector.vision.profile import get_board_profile


def test_create_default_backend_uses_profile_quad(tmp_path):
    model_path = tmp_path / "board_state_patch_v1.onnx"
    model_path.write_bytes(b"fake")
    profile = get_board_profile("qq_platform")

    backend = create_default_backend(
        model_path=model_path,
        profile=profile,
        onnx_backend_factory=lambda _model_path, _profile: "onnx",
        calibrated_backend_factory=lambda _profile: "calibrated",
        legacy_backend_factory=lambda _profile: "legacy",
    )

    assert backend == "calibrated"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vision_onnx_backend.py::test_create_default_backend_uses_profile_quad -v`
Expected: FAIL until smoke/training and backend signatures are profile-aware everywhere.

- [ ] **Step 3: Write minimal implementation**

```python
def run_smoke(
    image_path: str | Path,
    output_dir: str | Path,
    model_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
    profile_name: str = "wechat_small_program_1",
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    vision_factory=None,
) -> dict:
    profile = get_board_profile(profile_name)
    if vision_factory is None:
        vision_factory = OnnxPatchVision
    vision = vision_factory(model_path=model_path, profile=profile, metadata_path=metadata_path)
    return run_smoke_with_vision(image_path=image_path, output_dir=output_dir, vision=vision)
```

```python
def run_minimal_training(
    image_paths: Iterable[str | Path] | None = None,
    profile_name: str = "wechat_small_program_1",
    output_dir: str | Path = "models/vision",
    patch_size: int = 48,
    epochs: int = 3,
    batch_size: int = 32,
) -> dict:
    profile = get_board_profile(profile_name)
    quad_path = profile.board_quad_path
    return train_with_profile(
        image_paths=image_paths,
        quad_path=quad_path,
        output_dir=output_dir,
        patch_size=patch_size,
        epochs=epochs,
        batch_size=batch_size,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_vision_onnx_backend.py tests/test_vision_train_patch_model.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add wuziqi_detector/vision/smoke_onnx.py wuziqi_detector/vision/train_patch_model.py wuziqi_detector/vision/__init__.py tests/test_vision_onnx_backend.py tests/test_vision_train_patch_model.py
git commit -m "feat: make vision tooling profile aware"
```
