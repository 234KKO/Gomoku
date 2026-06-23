# New Platform Confirm Click And Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 支持新平台落子后的绿色小勾二次确认，并在行为稳定后删除重构遗留的旧胶水代码。

**Architecture:** 二次确认不写进推荐引擎，也不改棋盘同步规则；新增一个小型视觉服务识别“绿色确认勾/黄色圆形确认按钮”，由 Tk UI 的自动落子流程在 pending move 期间调用。旧代码删除采用删除优先、测试保护的方式，只移除已经被 `services/`、`application/`、`ui/` 替代的重复逻辑，保留仍作为 fallback 的视觉和引擎模块。

**Tech Stack:** Python 3.13, Tkinter, OpenCV, NumPy, pytest, 当前 `wuziqi_detector` 分层结构。

---

## 背景和约束

新平台落子流程有两步：

1. 点击推荐落点。
2. 点击棋子附近出现的绿色小勾确认按钮。

用户给的两张图：

- `img/image copy 2.png`：完整棋盘，绿色小勾在落子点上方偏左。
- `img/image copy 3.png`：局部裁剪，绿色小勾区域更清晰。

当前自动落子只做第一步。落子后程序进入 `auto_play_pending_move` 状态，并通过 `_schedule_fast_redetect()` 快速重检等待棋盘变化。如果平台要求点击绿色小勾才正式提交，棋盘不会变化，pending move 会一直等待或重试。

这次实现必须满足：

- 默认兼容旧平台：没有绿色确认按钮时，不额外点击。
- 只在自动落子 pending 状态下尝试二次确认。
- 不把绿色按钮当成棋子或遮挡修复的一部分。
- 不删除 `vision/legacy.py`、`detector.py`、`CalibratedRuleVision` 等仍被运行路径使用的 fallback。

---

## 文件结构

### 新建文件

- `wuziqi_detector/services/auto_play/confirm_button.py`
  - 只负责从截图中找确认按钮，返回裁剪图坐标。
  - 不知道 Tk、不知道屏幕缩放、不执行点击。

- `tests/test_auto_play_confirm_button.py`
  - 用 `img/image copy 2.png`、`img/image copy 3.png` 做真实图片回归。
  - 覆盖能找到绿色小勾、空棋盘/普通棋盘找不到、屏幕坐标映射正确。

### 修改文件

- `wuziqi_detector/services/auto_play/__init__.py`
  - 导出 `ConfirmButtonDetection` 和 `detect_confirm_button`。

- `app.py`
  - 导入确认按钮检测服务。
  - 增加二次确认 pending 状态。
  - 在自动落子点击后设置确认 pending。
  - 在快速重检期间优先尝试点击绿色确认按钮。

- `tests/test_app.py`
  - 增加 UI 胶水测试：自动落子后会设置确认 pending；检测到确认按钮后点击屏幕点；没有按钮不点击；确认点击只发生一次。

- `troubleshooting/new-platform-confirm-click.md`
  - 可选，记录平台二次确认现象、排查方式和回归图。

### 旧代码删除候选

- `app.py` 中已经迁移到 `wuziqi_detector/services/recommendation/poison_guard.py` 的重复候选选择逻辑。
- `app.py` 中已经迁移到 `wuziqi_detector/services/sync/board_sync.py` 的思考期间棋盘同步判断包装。
- `tests/test_app.py` 中已经有服务层等价测试覆盖的重复业务测试。

保留：

- `wuziqi_detector/vision/legacy.py`：仍是 `VisionEngine` 后端 fallback。
- `wuziqi_detector/detector.py`：仍被 `CalibratedRuleVision` 用于当前网格检测和锁定采样。
- `app.py` 中 Tk UI、截图、线程调度、状态栏更新、点击调用等真正 UI glue。

---

## Task 1: 绿色确认按钮识别服务

**Files:**

- Create: `wuziqi_detector/services/auto_play/confirm_button.py`
- Modify: `wuziqi_detector/services/auto_play/__init__.py`
- Test: `tests/test_auto_play_confirm_button.py`

- [ ] **Step 1: 写失败测试，真实局部图能找到绿色小勾**

Create `tests/test_auto_play_confirm_button.py`:

```python
import cv2

from wuziqi_detector.services.auto_play.confirm_button import detect_confirm_button


def test_detect_confirm_button_finds_green_check_in_crop():
    image = cv2.imread(r"img/image copy 3.png")

    detection = detect_confirm_button(image)

    assert detection is not None
    assert 50 <= detection.center[0] <= 76
    assert 32 <= detection.center[1] <= 56
    assert detection.area >= 400
```

- [ ] **Step 2: 运行测试确认失败**

Run:

```powershell
python -m pytest tests/test_auto_play_confirm_button.py::test_detect_confirm_button_finds_green_check_in_crop -q
```

Expected:

```text
FAIL ModuleNotFoundError: No module named 'wuziqi_detector.services.auto_play.confirm_button'
```

- [ ] **Step 3: 实现最小检测服务**

Create `wuziqi_detector/services/auto_play/confirm_button.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ConfirmButtonDetection:
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    area: int


def detect_confirm_button(image_bgr: np.ndarray | None) -> ConfirmButtonDetection | None:
    if image_bgr is None or image_bgr.size == 0:
        return None

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    green = (
        (hue >= 35)
        & (hue <= 90)
        & (saturation >= 80)
        & (value >= 120)
    ).astype(np.uint8)

    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(green, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < 120:
            continue
        if width < 12 or height < 10:
            continue
        if width > image_bgr.shape[1] * 0.60 or height > image_bgr.shape[0] * 0.60:
            continue
        score = int(area)
        if best is None or score > best[0]:
            center_x, center_y = centroids[index]
            best = (
                score,
                ConfirmButtonDetection(
                    center=(int(round(center_x)), int(round(center_y))),
                    bbox=(int(x), int(y), int(width), int(height)),
                    area=int(area),
                ),
            )

    return None if best is None else best[1]
```

- [ ] **Step 4: 运行局部图测试确认通过**

Run:

```powershell
python -m pytest tests/test_auto_play_confirm_button.py::test_detect_confirm_button_finds_green_check_in_crop -q
```

Expected:

```text
1 passed
```

- [ ] **Step 5: 增加完整图、空图、普通棋盘回归测试**

Append to `tests/test_auto_play_confirm_button.py`:

```python
import numpy as np


def test_detect_confirm_button_finds_green_check_in_full_board():
    image = cv2.imread(r"img/image copy 2.png")

    detection = detect_confirm_button(image)

    assert detection is not None
    assert 390 <= detection.center[0] <= 420
    assert 260 <= detection.center[1] <= 292
    assert detection.area >= 400


def test_detect_confirm_button_ignores_empty_board_like_image():
    image = np.full((240, 240, 3), (170, 190, 150), dtype=np.uint8)
    for value in np.linspace(20, 220, 15, dtype=np.int32):
        cv2.line(image, (20, int(value)), (220, int(value)), (90, 80, 65), 2)
        cv2.line(image, (int(value), 20), (int(value), 220), (90, 80, 65), 2)

    detection = detect_confirm_button(image)

    assert detection is None


def test_detect_confirm_button_returns_none_for_empty_input():
    assert detect_confirm_button(None) is None
    assert detect_confirm_button(np.empty((0, 0, 3), dtype=np.uint8)) is None
```

- [ ] **Step 6: 导出服务 API**

Modify `wuziqi_detector/services/auto_play/__init__.py`:

```python
from .confirm_button import ConfirmButtonDetection, detect_confirm_button
from .policy import AutoPlayDecision, AutoPlayPolicy

__all__ = [
    "AutoPlayDecision",
    "AutoPlayPolicy",
    "ConfirmButtonDetection",
    "detect_confirm_button",
]
```

- [ ] **Step 7: 运行确认按钮测试**

Run:

```powershell
python -m pytest tests/test_auto_play_confirm_button.py -q
```

Expected:

```text
4 passed
```

- [ ] **Step 8: Commit**

```powershell
git add wuziqi_detector/services/auto_play/confirm_button.py wuziqi_detector/services/auto_play/__init__.py tests/test_auto_play_confirm_button.py
git commit -m "feat: detect new platform confirm button"
```

---

## Task 2: 屏幕坐标映射和一次性确认点击

**Files:**

- Modify: `app.py`
- Test: `tests/test_app.py`

- [ ] **Step 1: 写失败测试，检测到确认按钮后点击屏幕点**

Append to `tests/test_app.py` near auto-play click tests:

```python
def test_auto_play_clicks_confirm_button_when_pending_confirmation(monkeypatch):
    class FakeDetection:
        center = (40, 30)
        area = 500
        bbox = (20, 15, 40, 30)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_pending_move = (7, 7)
    app.auto_play_confirm_pending = True
    app.auto_play_confirm_clicked = False
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.image_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    monkeypatch.setattr(app_module, "detect_confirm_button", lambda image: FakeDetection())

    assert app._try_auto_play_confirm_button() is True
    assert clicks == [(140, 230)]
    assert app.auto_play_confirm_clicked is True
```

- [ ] **Step 2: 运行测试确认失败**

Run:

```powershell
python -m pytest tests/test_app.py::test_auto_play_clicks_confirm_button_when_pending_confirmation -q
```

Expected:

```text
FAIL AttributeError: 'WuziqiDetectorApp' object has no attribute '_try_auto_play_confirm_button'
```

- [ ] **Step 3: 在 app.py 中导入检测服务**

Modify imports in `app.py`:

```python
from wuziqi_detector.services.auto_play import detect_confirm_button
```

- [ ] **Step 4: 初始化确认状态**

In `WuziqiDetectorApp.__init__`, next to `auto_play_pending_move`:

```python
self.auto_play_confirm_pending = False
self.auto_play_confirm_clicked = False
```

In `open_image()`, `select_screen_region()`, `_reset_recommendation_state_for_new_game()`, and `on_auto_play_changed()` when disabling auto play:

```python
self.auto_play_confirm_pending = False
self.auto_play_confirm_clicked = False
```

- [ ] **Step 5: 实现确认按钮屏幕坐标映射**

Add helper near `screen_point_for_board_move()`:

```python
def screen_point_for_confirm_button(detection, capture_scaled_rect):
    if detection is None or capture_scaled_rect is None:
        return None
    left, top, _right, _bottom = capture_scaled_rect
    x, y = detection.center
    return int(round(left + float(x))), int(round(top + float(y)))
```

Add app method near `_retry_pending_auto_play()`:

```python
def _try_auto_play_confirm_button(self):
    if not self.__dict__.get("auto_play_confirm_pending"):
        return False
    if self.__dict__.get("auto_play_confirm_clicked"):
        return False
    detection = detect_confirm_button(self.__dict__.get("image_bgr"))
    point = screen_point_for_confirm_button(detection, self.__dict__.get("last_capture_scaled_rect"))
    if point is None:
        logger.info("auto_play_confirm button not found pending_move=%s", self.__dict__.get("auto_play_pending_move"))
        return False
    try:
        self._click_screen_point(point)
    except Exception as exc:
        logger.exception("auto_play_confirm click failed: %s", exc)
        return False
    self.auto_play_confirm_clicked = True
    logger.info(
        "auto_play_confirm clicked point=%s pending_move=%s area=%s",
        point,
        self.__dict__.get("auto_play_pending_move"),
        getattr(detection, "area", None),
    )
    return True
```

- [ ] **Step 6: 运行确认点击测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_auto_play_clicks_confirm_button_when_pending_confirmation -q
```

Expected:

```text
1 passed
```

- [ ] **Step 7: 写失败测试，没有按钮时不点击**

Append:

```python
def test_auto_play_confirm_button_does_not_click_when_absent(monkeypatch):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_pending_move = (7, 7)
    app.auto_play_confirm_pending = True
    app.auto_play_confirm_clicked = False
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.image_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    monkeypatch.setattr(app_module, "detect_confirm_button", lambda image: None)

    assert app._try_auto_play_confirm_button() is False
    assert clicks == []
    assert app.auto_play_confirm_clicked is False
```

- [ ] **Step 8: 写失败测试，已经点过确认不重复点击**

Append:

```python
def test_auto_play_confirm_button_clicks_only_once(monkeypatch):
    class FakeDetection:
        center = (40, 30)
        area = 500
        bbox = (20, 15, 40, 30)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_pending_move = (7, 7)
    app.auto_play_confirm_pending = True
    app.auto_play_confirm_clicked = False
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.image_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    monkeypatch.setattr(app_module, "detect_confirm_button", lambda image: FakeDetection())

    assert app._try_auto_play_confirm_button() is True
    assert app._try_auto_play_confirm_button() is False
    assert clicks == [(140, 230)]
```

- [ ] **Step 9: 运行三个确认点击测试**

Run:

```powershell
python -m pytest tests/test_app.py -k "confirm_button" -q
```

Expected:

```text
3 passed
```

- [ ] **Step 10: Commit**

```powershell
git add app.py tests/test_app.py
git commit -m "feat: click confirm button after auto play"
```

---

## Task 3: 接入自动落子后的快速重检流程

**Files:**

- Modify: `app.py`
- Test: `tests/test_app.py`

- [ ] **Step 1: 写失败测试，自动落子后设置确认 pending**

Append:

```python
def test_auto_play_sets_confirm_pending_after_clicking_move():
    class FakeVar:
        def get(self):
            return True

    class FakeColorVar:
        def get(self):
            return "white"

    class FakeStatus:
        def get(self):
            return ""

        def set(self, value):
            self.value = value

    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[7, 7] = [20, 30]
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 8] = BLACK

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_enabled_var = FakeVar()
    app.own_color_var = FakeColorVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.auto_play_confirm_pending = False
    app.auto_play_confirm_clicked = False
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=stones,
    )
    app.status_var = FakeStatus()
    app._click_screen_point = lambda point: None
    app._schedule_fast_redetect = lambda: None

    app._maybe_auto_play_recommendation({"request_id": 12, "move": (7, 7)})

    assert app.auto_play_confirm_pending is True
    assert app.auto_play_confirm_clicked is False
```

- [ ] **Step 2: 运行测试确认失败**

Run:

```powershell
python -m pytest tests/test_app.py::test_auto_play_sets_confirm_pending_after_clicking_move -q
```

Expected:

```text
FAIL assert False is True
```

- [ ] **Step 3: 自动落子后设置确认 pending**

Modify `_maybe_auto_play_recommendation()` after `self.auto_play_pending_move = move`:

```python
self.auto_play_confirm_pending = True
self.auto_play_confirm_clicked = False
```

- [ ] **Step 4: pending 释放时清掉确认状态**

Modify `_release_auto_play_pending_if_observed()` in both branches that clear pending:

```python
self.auto_play_confirm_pending = False
self.auto_play_confirm_clicked = False
```

Modify `_apply_board_change()` in `own_move_confirmed` branch after `self.auto_play_pending_move = None`:

```python
self.auto_play_confirm_pending = False
self.auto_play_confirm_clicked = False
```

- [ ] **Step 5: 快速重检期间优先尝试确认按钮**

Modify `_schedule_fast_redetect()` inside `_try()` after `capture_tracked_region()` succeeds and before `_detect_loaded_image()`:

```python
if self.capture_tracked_region():
    self._try_auto_play_confirm_button()
    self._detect_loaded_image(show_busy=False)
```

Do not return after clicking confirm. Detection still needs to run to release `pending_move` when the platform commits the move.

- [ ] **Step 6: 运行接入测试**

Run:

```powershell
python -m pytest tests/test_app.py -k "auto_play and confirm" -q
```

Expected:

```text
all selected tests passed
```

- [ ] **Step 7: 手动验证命令**

Run the GUI:

```powershell
python app.py
```

Manual expected:

1. 自动落子点击推荐点。
2. 新平台出现绿色小勾。
3. 程序在快速重检期间点击绿色小勾。
4. 棋盘出现我方棋子后 `auto_play_pending_move` 清空。
5. 旧平台没有绿色小勾时，不发生额外点击。

- [ ] **Step 8: Commit**

```powershell
git add app.py tests/test_app.py
git commit -m "fix: confirm auto played move on new platform"
```

---

## Task 4: 旧代码删除前的边界审计

**Files:**

- Read: `app.py`
- Read: `wuziqi_detector/services/recommendation/poison_guard.py`
- Read: `wuziqi_detector/services/recommendation/pipeline.py`
- Read: `wuziqi_detector/services/sync/board_sync.py`
- Read: `wuziqi_detector/ui/view_model.py`
- Test: existing architecture tests

- [ ] **Step 1: 建立删除候选清单**

Run:

```powershell
rg -n "_ordered_poison_check_candidates|_expanded_poison_check_candidates|_move_is_poisoned|_select_non_poisoned_engine_move|_thinking_change_signature|_is_stable_eligible_thinking_change|format_analysis_summary|format_move_sequence" app.py wuziqi_detector tests
```

Expected:

```text
Output lists all references. A function may only be deleted if every production reference has moved to services/ui modules and tests cover that module directly.
```

- [ ] **Step 2: 运行当前回归基线**

Run:

```powershell
python -m pytest -q --basetemp pytest_tmp -p no:cacheprovider
```

Expected:

```text
376+ tests passed
```

- [ ] **Step 3: 标记不能删除的旧名**

Keep these until a separate migration removes their last production caller:

```text
app.py::screen_point_for_board_move
app.py::_click_screen_point
app.py::_detect_board_state
app.py::_update_recommendation
wuziqi_detector/vision/legacy.py
wuziqi_detector/detector.py
```

Reason:

```text
They still participate in UI glue, fallback detection, or automatic click flow.
```

- [ ] **Step 4: Commit audit note if needed**

If a written audit note is useful, create `troubleshooting/refactor-cleanup-boundaries.md`:

```markdown
# Refactor Cleanup Boundaries

Keep `vision/legacy.py` and `detector.py`; they are fallback/runtime dependencies, not dead code.
Cleanup should focus on duplicate helper logic left in `app.py` after service extraction.
```

Commit:

```powershell
git add troubleshooting/refactor-cleanup-boundaries.md
git commit -m "docs: record refactor cleanup boundaries"
```

---

## Task 5: 删除推荐毒手检查重复胶水

**Files:**

- Modify: `app.py`
- Modify: `tests/test_app.py`
- Test: `tests/test_recommendation_poison_guard.py`
- Test: `tests/test_recommendation_pipeline.py`

- [ ] **Step 1: 确认服务层覆盖已存在**

Run:

```powershell
python -m pytest tests/test_recommendation_poison_guard.py tests/test_recommendation_pipeline.py -q
```

Expected:

```text
all tests passed
```

- [ ] **Step 2: 删除 app.py 中只转调服务的重复函数**

Candidate deletion only if `rg` confirms no direct production caller remains except tests:

```text
_ordered_poison_check_candidates
_expanded_poison_check_candidates
_move_is_poisoned
_select_non_poisoned_engine_move
```

If `_compute_recommendation()` still calls app methods, first change it to pass service functions directly through `RecommendationContext`, or keep the wrappers for this pass.

Minimal safe rule:

```text
Do not delete a wrapper if deleting it requires changing recommendation behavior in the same commit.
```

- [ ] **Step 3: 迁移/删除重复 app 测试**

For tests in `tests/test_app.py` that only assert poison guard internals, move the assertion to one of:

```text
tests/test_recommendation_poison_guard.py
tests/test_recommendation_pipeline.py
```

Do not delete end-to-end app tests that prove GUI recommendation output still calls auto play or updates status.

- [ ] **Step 4: 运行推荐相关测试**

Run:

```powershell
python -m pytest tests/test_recommendation_poison_guard.py tests/test_recommendation_pipeline.py tests/test_app.py -k "recommendation or poison or compute" -q
```

Expected:

```text
all selected tests passed
```

- [ ] **Step 5: Commit**

```powershell
git add app.py tests/test_app.py tests/test_recommendation_poison_guard.py tests/test_recommendation_pipeline.py
git commit -m "refactor: remove duplicate recommendation glue"
```

---

## Task 6: 删除思考期间棋盘同步重复胶水

**Files:**

- Modify: `app.py`
- Modify: `tests/test_app.py`
- Test: `tests/test_board_sync_service.py`
- Test: `tests/test_board_tracker.py`

- [ ] **Step 1: 确认 sync 服务覆盖**

Run:

```powershell
python -m pytest tests/test_board_sync_service.py tests/test_board_tracker.py -q
```

Expected:

```text
all tests passed
```

- [ ] **Step 2: 删除已迁移的 app 私有包装**

Candidate deletion only if `rg` confirms no production caller remains:

```text
_thinking_change_signature
_is_stable_eligible_thinking_change
```

The app should call:

```python
decide_thinking_board_observation(...)
```

and use returned `BoardSyncDecision` directly.

- [ ] **Step 3: 保留必要 UI 状态协调**

Keep these in `app.py` for now:

```text
_handle_detection_while_thinking
_preview_tracker_update
_accept_tracker_update
_resolve_pending_finished_recommendation
```

Reason:

```text
They coordinate Tk UI fields, pending recommendation results, and current tracker state.
They are not pure service logic yet.
```

- [ ] **Step 4: 迁移重复测试**

If `tests/test_app.py` has tests that only check pure decision results from `decide_thinking_board_observation`, move them to `tests/test_board_sync_service.py`.

Keep tests that check:

```text
status_var changes
pending_finished_recommendation handling
recommendation_in_progress cancellation
auto_play_pending_move release
```

- [ ] **Step 5: 运行 sync 和 app 相关测试**

Run:

```powershell
python -m pytest tests/test_board_sync_service.py tests/test_board_tracker.py tests/test_app.py -k "thinking or board_sync or pending" -q
```

Expected:

```text
all selected tests passed
```

- [ ] **Step 6: Commit**

```powershell
git add app.py tests/test_app.py tests/test_board_sync_service.py
git commit -m "refactor: remove duplicate board sync glue"
```

---

## Task 7: 收尾验证和文档更新

**Files:**

- Modify: `troubleshooting/new-platform-confirm-click.md` if created
- Modify: `docs/superpowers/plans/2026-06-23-new-platform-confirm-click-and-cleanup.md` only if implementation discovers a mismatch

- [ ] **Step 1: 全量测试**

Run:

```powershell
python -m pytest -q --basetemp pytest_tmp -p no:cacheprovider
```

Expected:

```text
all tests passed
```

- [ ] **Step 2: 架构边界测试**

Run:

```powershell
python -m pytest tests/test_architecture_boundaries.py tests/test_ports_contracts.py tests/test_application_kernel_imports.py -q
```

Expected:

```text
all tests passed
```

- [ ] **Step 3: 手动新平台验证**

Run:

```powershell
python app.py
```

Manual checklist:

```text
[ ] 自动推荐落点出现
[ ] 自动点击推荐落点
[ ] 绿色小勾出现
[ ] 程序点击绿色小勾
[ ] pending move 释放
[ ] 后续回合继续自动检测和推荐
[ ] 没有出现第九回合 0.2s 循环思考
```

- [ ] **Step 4: 确认无临时文件**

Run:

```powershell
git status --short
```

Expected:

```text
Only intentional source/test/doc changes are listed.
No pytest_tmp, __pycache__, or generated logs are staged.
```

- [ ] **Step 5: 最终 commit**

```powershell
git add docs/superpowers/plans/2026-06-23-new-platform-confirm-click-and-cleanup.md troubleshooting/new-platform-confirm-click.md
git commit -m "docs: document new platform confirm click cleanup plan"
```

---

## 风险和回滚

### 误点绿色棋盘元素

风险：棋盘星位或绿色边框被误识别。

控制：

- 只在 `auto_play_confirm_pending=True` 时检测。
- 过滤过大连通域。
- 用真实完整图和空棋盘图回归。

回滚：

```powershell
git revert <confirm-click-commit>
```

### 旧平台多一次无效检测

风险：旧平台没有绿色小勾，每次 pending 都会做一次 OpenCV HSV 检测。

控制：

- 检测只在快速重检的少数帧发生。
- 未找到按钮时不点击、不改 pending。

### 删除旧代码删过头

风险：`app.py` 仍承担 UI glue，一次删太多会破坏稳定流程。

控制：

- 删除分两小步，每步先跑相关服务测试，再跑 app 选择性测试。
- 不删除 fallback 视觉路径。
- 不把行为变化和删除旧代码放进同一个 commit。

---

## 完成标准

功能完成必须同时满足：

1. `tests/test_auto_play_confirm_button.py` 通过。
2. `tests/test_app.py -k "auto_play and confirm"` 通过。
3. 全量 `pytest` 通过。
4. 新平台手动验证确认绿色小勾被点击。
5. 旧平台或无确认按钮截图不会额外点击。
6. 旧代码删除 commit 没有删除仍被 fallback 使用的模块。
