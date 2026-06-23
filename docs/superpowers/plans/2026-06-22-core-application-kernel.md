# Core Application Kernel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 重建一个纯 Python 核心应用内核，让 UI、视觉、引擎、屏幕采集、开局库和 Win32 点击通过端口与适配器接入，最终让 `app.py` 退回薄入口和兼容层。

**Architecture:** 按 `domain -> services -> application -> ui/adapters` 的依赖方向迁移。迁移期间保留 `WuziqiDetectorApp` 旧方法签名作为薄包装，先让新模块承接状态和服务，再把 UI 接到内核。

**Tech Stack:** Python 3、dataclasses、typing.Protocol、numpy、pytest、现有 Tk/cv2/PIL/ctypes/Rapfi 适配代码。

---

## 0. Subagent 总规则

每个 subagent 必须把本任务当成独立小交付。不要依赖聊天上下文；先读本文档、`docs/superpowers/specs/2026-06-22-core-application-kernel-design.md`、`docs/refactor-plan.md` 和任务列出的源文件。

每个 subagent 的固定流程：

- [ ] 运行 `git status --short`，确认只会触碰本任务允许的文件。
- [ ] 如果仓库根目录有 `.codegraph/`，先用 CodeGraph 查看将修改的符号，再读文件。
- [ ] 先写或迁移测试，再改实现。
- [ ] 每次只做本任务目标，不顺手修算法、不改 UI 文案、不调整默认配置。
- [ ] 任务完成后运行本任务测试命令和 `python -m pytest -q`。
- [ ] 输出交接摘要：改了哪些文件、哪些测试通过、是否存在未解决风险。
- [ ] 如被授权提交，使用任务给出的 commit message；未获授权时只保留工作树改动。

并行规则：

- 任务 01 至 07 主要新增目录和纯模型，可以按依赖顺序快速派发；不要并行修改同一个新文件。
- 任何修改 `app.py` 的任务必须串行执行。
- 任务 14 至 18 涉及推荐和棋盘同步高风险区，必须串行执行。
- 任务 19 至 21 涉及 UI 接入，必须在 application/service 任务稳定后执行。

全局禁止事项：

- 不删除旧 `WuziqiDetectorApp` 方法，除非本计划明确要求。
- 不让 `domain` import `tkinter`、`cv2`、`PIL`、`ctypes`、`subprocess`。
- 不让 `services` import `tkinter` 或直接调用 Win32 点击。
- 不把 Tk `StringVar` / `BooleanVar` 放进 application/domain 状态。
- 不在重构任务里改变推荐算法、视觉算法、棋盘坐标语义、自动落子默认策略。

## 1. 文件结构目标

最终将逐步形成以下结构。本计划按小任务创建，不要求第一个任务一次建完所有目录。

```text
wuziqi_detector/
  domain/
    __init__.py
    model.py
    events.py
  ports/
    __init__.py
    books.py
    capture.py
    engine.py
    input.py
    vision.py
  application/
    __init__.py
    commands.py
    effects.py
    kernel.py
    state.py
    view_state.py
  services/
    __init__.py
    auto_play/
      __init__.py
      policy.py
    recommendation/
      __init__.py
      pipeline.py
      poison_guard.py
    sync/
      __init__.py
      board_sync.py
    vision/
      __init__.py
      state_mapper.py
  adapters/
    __init__.py
    book_repository.py
    engine_adapter.py
    screen_capture_adapter.py
    vision_adapter.py
    win32_input.py
  ui/
    __init__.py
    settings_dialog.py
    tk_app.py
    view_model.py
```

测试目标结构：

```text
tests/
  test_architecture_boundaries.py
  test_domain_model.py
  test_domain_events.py
  test_ports_contracts.py
  test_application_state.py
  test_application_kernel.py
  test_auto_play_policy.py
  test_recommendation_poison_guard.py
  test_recommendation_pipeline.py
  test_board_sync_service.py
  test_vision_state_mapper.py
```

---

## Task 01: 建立架构边界测试

**Subagent mission:** 创建依赖方向护栏，防止后续新模块把 Tk、Win32、cv2、PIL 泄漏进核心层。

**Can run in parallel:** 否，作为所有新增模块任务的前置。

**Read first:**

- `docs/superpowers/specs/2026-06-22-core-application-kernel-design.md`
- `wuziqi_detector/`

**Files:**

- Create: `tests/test_architecture_boundaries.py`

- [ ] **Step 1: 写边界测试**

创建 `tests/test_architecture_boundaries.py`，内容如下：

```python
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "wuziqi_detector"


def _imports_for(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    return imports


def _python_files(package_part: str) -> list[Path]:
    base = PACKAGE / package_part
    if not base.exists():
        return []
    return sorted(path for path in base.rglob("*.py") if path.name != "__init__.py")


def test_domain_has_no_ui_or_infrastructure_imports():
    forbidden = {"tkinter", "cv2", "PIL", "ctypes", "subprocess"}
    offenders = []
    for path in _python_files("domain"):
        used = _imports_for(path) & forbidden
        if used:
            offenders.append((path.relative_to(ROOT).as_posix(), sorted(used)))

    assert offenders == []


def test_services_do_not_import_tk_or_win32_details():
    forbidden = {"tkinter", "ctypes"}
    offenders = []
    for path in _python_files("services"):
        used = _imports_for(path) & forbidden
        if used:
            offenders.append((path.relative_to(ROOT).as_posix(), sorted(used)))

    assert offenders == []


def test_application_does_not_import_tk_components():
    forbidden = {"tkinter", "ctypes"}
    offenders = []
    for path in _python_files("application"):
        used = _imports_for(path) & forbidden
        if used:
            offenders.append((path.relative_to(ROOT).as_posix(), sorted(used)))

    assert offenders == []
```

- [ ] **Step 2: 运行测试**

Run:

```powershell
python -m pytest tests/test_architecture_boundaries.py -q
```

Expected:

```text
3 passed
```

当前新目录还不存在，测试应通过并成为后续护栏。

- [ ] **Step 3: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 4: 交接**

如果被授权提交：

```powershell
git add tests/test_architecture_boundaries.py
git commit -m "test: add architecture boundary guardrails"
```

交接摘要必须写明：边界测试覆盖 `domain`、`services`、`application` 三层。

---

## Task 02: 创建 domain 基础模型

**Subagent mission:** 建立纯领域数据模型，先只覆盖无副作用状态容器，不迁移复杂规则。

**Can run in parallel:** 否，依赖 Task 01。

**Read first:**

- `wuziqi_detector/game_logic.py`
- `tests/test_game_logic.py`

**Files:**

- Create: `wuziqi_detector/domain/__init__.py`
- Create: `wuziqi_detector/domain/model.py`
- Create: `tests/test_domain_model.py`

- [ ] **Step 1: 写领域模型测试**

创建 `tests/test_domain_model.py`：

```python
import numpy as np

from wuziqi_detector.domain.model import (
    AutoPlayState,
    BoardSnapshot,
    DetectionSnapshot,
    Move,
    RecommendationResult,
)
from wuziqi_detector.game_logic import BLACK, WHITE


def test_board_snapshot_copies_board_and_freezes_history():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    snapshot = BoardSnapshot.from_board(board, move_history=[(7, 7, BLACK)])
    board[7, 7] = WHITE

    assert snapshot.board[7, 7] == BLACK
    assert snapshot.move_history == ((7, 7, BLACK),)


def test_detection_snapshot_copies_optional_arrays():
    stones = np.zeros((15, 15), dtype=np.uint8)
    confidence = np.ones((15, 15), dtype=np.float32)

    snapshot = DetectionSnapshot.from_observation(
        found=True,
        stones=stones,
        confidence=confidence,
        unknown_mask=None,
        method="test",
    )
    stones[0, 0] = BLACK
    confidence[0, 0] = 0.0

    assert snapshot.stones[0, 0] == 0
    assert snapshot.confidence[0, 0] == 1.0
    assert snapshot.unknown_mask is None
    assert snapshot.method == "test"


def test_recommendation_result_uses_tuple_collections():
    result = RecommendationResult(
        move=Move(7, 7),
        source="engine",
        status="engine",
        urgent_moves=[(7, 8)],
        engine_move=(7, 7),
        candidates=[(7, 7), (8, 8)],
        analysis=None,
    )

    assert result.urgent_moves == ((7, 8),)
    assert result.candidates == ((7, 7), (8, 8))


def test_auto_play_state_records_pending_move_and_request():
    state = AutoPlayState(pending_move=(6, 6), played_request_id=3)

    assert state.pending_move == (6, 6)
    assert state.played_request_id == 3
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_domain_model.py -q
```

Expected: 失败，提示 `ModuleNotFoundError` 或相关类未定义。

- [ ] **Step 3: 实现领域模型**

创建 `wuziqi_detector/domain/__init__.py`：

```python
from .model import (
    AutoPlayState,
    BoardSnapshot,
    DetectionSnapshot,
    Move,
    RecommendationResult,
    ThinkingState,
)

__all__ = [
    "AutoPlayState",
    "BoardSnapshot",
    "DetectionSnapshot",
    "Move",
    "RecommendationResult",
    "ThinkingState",
]
```

创建 `wuziqi_detector/domain/model.py`：

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, NamedTuple

import numpy as np

from wuziqi_detector.engine import EngineAnalysis
from wuziqi_detector.game_logic import MoveHistory


class Move(NamedTuple):
    row: int
    col: int


def _move_tuple(move: tuple[int, int] | Move | None) -> tuple[int, int] | None:
    if move is None:
        return None
    return (int(move[0]), int(move[1]))


def _move_sequence(moves: Iterable[tuple[int, int] | Move]) -> tuple[tuple[int, int], ...]:
    return tuple(_move_tuple(move) for move in moves if move is not None)


@dataclass(frozen=True)
class BoardSnapshot:
    board: np.ndarray
    move_history: tuple[tuple[int, int, int], ...] = ()

    @classmethod
    def from_board(
        cls,
        board: np.ndarray,
        move_history: MoveHistory | Iterable[tuple[int, int, int]] | None = None,
    ) -> "BoardSnapshot":
        history = tuple((int(row), int(col), int(color)) for row, col, color in (move_history or ()))
        return cls(board=np.asarray(board).copy(), move_history=history)


@dataclass(frozen=True)
class DetectionSnapshot:
    found: bool
    stones: np.ndarray | None
    confidence: np.ndarray | None
    unknown_mask: np.ndarray | None
    method: str

    @classmethod
    def from_observation(
        cls,
        *,
        found: bool,
        stones: np.ndarray | None,
        confidence: np.ndarray | None,
        unknown_mask: np.ndarray | None,
        method: str,
    ) -> "DetectionSnapshot":
        return cls(
            found=bool(found),
            stones=np.asarray(stones).copy() if stones is not None else None,
            confidence=np.asarray(confidence).copy() if confidence is not None else None,
            unknown_mask=np.asarray(unknown_mask).copy() if unknown_mask is not None else None,
            method=str(method),
        )


@dataclass(frozen=True)
class RecommendationResult:
    move: tuple[int, int] | Move | None
    source: str
    status: str
    urgent_moves: Iterable[tuple[int, int] | Move] = ()
    engine_move: tuple[int, int] | Move | None = None
    candidates: Iterable[tuple[int, int] | Move] = ()
    analysis: EngineAnalysis | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "move", _move_tuple(self.move))
        object.__setattr__(self, "engine_move", _move_tuple(self.engine_move))
        object.__setattr__(self, "urgent_moves", _move_sequence(self.urgent_moves))
        object.__setattr__(self, "candidates", _move_sequence(self.candidates))


@dataclass(frozen=True)
class ThinkingState:
    in_progress: bool = False
    request_id: int = 0
    visual_untrusted: bool = False
    untrusted_reason: str | None = None
    board_snapshot: BoardSnapshot | None = None


@dataclass(frozen=True)
class AutoPlayState:
    pending_move: tuple[int, int] | None = None
    played_request_id: int | None = None
```

- [ ] **Step 4: 运行本任务测试**

Run:

```powershell
python -m pytest tests/test_domain_model.py tests/test_architecture_boundaries.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: add core domain models
```

交接摘要必须说明：domain 仍会 import `numpy` 和现有 `EngineAnalysis` 类型；没有引入 Tk/cv2/PIL/ctypes。

---

## Task 03: 创建 domain 事件和副作用请求模型

**Subagent mission:** 定义内核对外发布的领域事件与副作用请求，让 application 可以表达“需要做什么”，但不直接执行副作用。

**Can run in parallel:** 否，依赖 Task 02。

**Read first:**

- `docs/superpowers/specs/2026-06-22-core-application-kernel-design.md`
- `wuziqi_detector/domain/model.py`

**Files:**

- Create: `wuziqi_detector/domain/events.py`
- Create: `wuziqi_detector/application/effects.py`
- Modify: `wuziqi_detector/domain/__init__.py`
- Create: `tests/test_domain_events.py`

- [ ] **Step 1: 写测试**

创建 `tests/test_domain_events.py`：

```python
import numpy as np

from wuziqi_detector.application.effects import ClickBoardPoint, StartEngineAnalysis
from wuziqi_detector.domain.events import (
    AutoPlayRequested,
    BoardSyncChanged,
    RecommendationFinished,
)
from wuziqi_detector.domain.model import BoardSnapshot, RecommendationResult
from wuziqi_detector.engine import EngineSettings
from wuziqi_detector.game_logic import BLACK


def test_recommendation_finished_wraps_result_and_request_id():
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")
    event = RecommendationFinished(request_id=5, result=result)

    assert event.request_id == 5
    assert event.result.move == (7, 7)


def test_board_sync_changed_records_before_and_after_snapshots():
    before = BoardSnapshot.from_board(np.zeros((15, 15), dtype=np.uint8))
    after_board = np.zeros((15, 15), dtype=np.uint8)
    after_board[7, 7] = BLACK
    after = BoardSnapshot.from_board(after_board, [(7, 7, BLACK)])

    event = BoardSyncChanged(previous=before, current=after, reason="normal_move")

    assert event.reason == "normal_move"
    assert event.current.move_history == ((7, 7, BLACK),)


def test_effect_models_hold_side_effect_requests_without_executing_them():
    analysis = StartEngineAnalysis(
        request_id=9,
        board=np.zeros((15, 15), dtype=np.uint8),
        own_color=BLACK,
        settings=EngineSettings(thread_num=2, hash_mb=64),
        move_history=((7, 7, BLACK),),
        engine_path="Rapfi-engine/pbrain-rapfi.exe",
    )
    click = ClickBoardPoint(move=(7, 7), screen_point=(100, 200), click_mode="single")

    assert analysis.request_id == 9
    assert analysis.move_history == ((7, 7, BLACK),)
    assert click.screen_point == (100, 200)


def test_auto_play_requested_keeps_move_and_request_id():
    event = AutoPlayRequested(request_id=12, move=(6, 8), reason="finished_recommendation")

    assert event.move == (6, 8)
    assert event.reason == "finished_recommendation"
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_domain_events.py -q
```

Expected: 失败，提示模块或类不存在。

- [ ] **Step 3: 实现事件模型**

创建 `wuziqi_detector/domain/events.py`：

```python
from __future__ import annotations

from dataclasses import dataclass

from .model import BoardSnapshot, RecommendationResult


@dataclass(frozen=True)
class BoardDetected:
    found: bool
    method: str


@dataclass(frozen=True)
class BoardSyncChanged:
    previous: BoardSnapshot | None
    current: BoardSnapshot
    reason: str


@dataclass(frozen=True)
class RecommendationStarted:
    request_id: int
    reason: str


@dataclass(frozen=True)
class RecommendationFinished:
    request_id: int
    result: RecommendationResult


@dataclass(frozen=True)
class AutoPlayRequested:
    request_id: int
    move: tuple[int, int]
    reason: str


@dataclass(frozen=True)
class AutoPlaySkipped:
    request_id: int
    reason: str
```

创建 `wuziqi_detector/application/effects.py`：

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wuziqi_detector.engine import EngineSettings


@dataclass(frozen=True)
class StartEngineAnalysis:
    request_id: int
    board: np.ndarray
    own_color: int
    settings: EngineSettings
    move_history: tuple[tuple[int, int, int], ...]
    engine_path: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "board", np.asarray(self.board).copy())


@dataclass(frozen=True)
class ClickBoardPoint:
    move: tuple[int, int]
    screen_point: tuple[int, int]
    click_mode: str


@dataclass(frozen=True)
class CaptureRegion:
    rect: tuple[int, int, int, int]
```

更新 `wuziqi_detector/domain/__init__.py`，保留已有导出并加入：

```python
from .events import (
    AutoPlayRequested,
    AutoPlaySkipped,
    BoardDetected,
    BoardSyncChanged,
    RecommendationFinished,
    RecommendationStarted,
)
```

`__all__` 中加入相同名称。

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_domain_events.py tests/test_domain_model.py tests/test_architecture_boundaries.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: add domain events and application effects
```

---

## Task 04: 创建端口 Protocol

**Subagent mission:** 定义内核依赖的抽象端口，为后续适配器和服务解耦打地基。

**Can run in parallel:** 否，依赖 Task 02 和 Task 03。

**Read first:**

- `wuziqi_detector/engine.py`
- `wuziqi_detector/vision/observation.py`
- `wuziqi_detector/screen_capture.py`

**Files:**

- Create: `wuziqi_detector/ports/__init__.py`
- Create: `wuziqi_detector/ports/books.py`
- Create: `wuziqi_detector/ports/capture.py`
- Create: `wuziqi_detector/ports/engine.py`
- Create: `wuziqi_detector/ports/input.py`
- Create: `wuziqi_detector/ports/vision.py`
- Create: `tests/test_ports_contracts.py`

- [ ] **Step 1: 写端口测试**

创建 `tests/test_ports_contracts.py`：

```python
import numpy as np

from wuziqi_detector.domain.model import DetectionSnapshot
from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK
from wuziqi_detector.ports.books import AntiBookPort, OpeningBookPort
from wuziqi_detector.ports.capture import CapturedImage, ScreenCapturePort
from wuziqi_detector.ports.engine import AnalysisEnginePort
from wuziqi_detector.ports.input import BoardClickPort
from wuziqi_detector.ports.vision import VisionPort


class FakeEngine:
    def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
        return EngineAnalysis(move=(7, 7), lines=[EngineLine("1", "0", [(7, 7)])], candidates=[(7, 7)])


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


def test_fake_books_satisfies_book_ports():
    books: OpeningBookPort = FakeBooks()
    anti: AntiBookPort = FakeBooks()

    assert books.find_move(np.zeros((15, 15), dtype=np.uint8), BLACK, ()) == (7, 7)
    assert anti.blocks((), (7, 7)) is False
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_ports_contracts.py -q
```

Expected: 失败，提示端口模块不存在。

- [ ] **Step 3: 实现端口**

创建 `wuziqi_detector/ports/engine.py`：

```python
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from wuziqi_detector.engine import EngineAnalysis, EngineSettings


class AnalysisEnginePort(Protocol):
    def analyze(
        self,
        board: np.ndarray,
        own_color: int,
        settings: EngineSettings,
        timeout_ms: int,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None = None,
        time_left_ms: int | None = None,
    ) -> EngineAnalysis:
        ...


class EngineFactoryPort(Protocol):
    def get(self, engine_path: str | Path | None) -> AnalysisEnginePort | None:
        ...
```

创建 `wuziqi_detector/ports/vision.py`：

```python
from __future__ import annotations

from typing import Protocol

from wuziqi_detector.domain.model import DetectionSnapshot


class VisionPort(Protocol):
    def observe(self, image) -> DetectionSnapshot:
        ...
```

创建 `wuziqi_detector/ports/input.py`：

```python
from __future__ import annotations

from typing import Protocol


class BoardClickPort(Protocol):
    def click(self, screen_point: tuple[int, int], click_mode: str) -> bool:
        ...
```

创建 `wuziqi_detector/ports/capture.py`：

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class CapturedImage:
    image: np.ndarray
    scaled_rect: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "image", np.asarray(self.image).copy())


class ScreenCapturePort(Protocol):
    def capture_region(self, rect: tuple[int, int, int, int]) -> CapturedImage:
        ...
```

创建 `wuziqi_detector/ports/books.py`：

```python
from __future__ import annotations

from typing import Protocol

import numpy as np


class OpeningBookPort(Protocol):
    def find_move(
        self,
        board: np.ndarray,
        own_color: int,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None,
    ) -> tuple[int, int] | None:
        ...


class AntiBookPort(Protocol):
    def blocks(
        self,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None,
        move: tuple[int, int] | None,
    ) -> bool:
        ...
```

创建 `wuziqi_detector/ports/__init__.py`：

```python
from .books import AntiBookPort, OpeningBookPort
from .capture import CapturedImage, ScreenCapturePort
from .engine import AnalysisEnginePort, EngineFactoryPort
from .input import BoardClickPort
from .vision import VisionPort

__all__ = [
    "AnalysisEnginePort",
    "AntiBookPort",
    "BoardClickPort",
    "CapturedImage",
    "EngineFactoryPort",
    "OpeningBookPort",
    "ScreenCapturePort",
    "VisionPort",
]
```

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_ports_contracts.py tests/test_architecture_boundaries.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: define application ports
```

---

## Task 05: 创建 ApplicationState 和 UiViewState

**Subagent mission:** 把业务状态和 UI 展示状态先建模，不接入 `app.py`。

**Can run in parallel:** 否，依赖 Task 02 和 Task 03。

**Read first:**

- `app.py` symbols around `WuziqiDetectorApp.__init__`
- `docs/superpowers/specs/2026-06-22-core-application-kernel-design.md` 的“状态归属”

**Files:**

- Create: `wuziqi_detector/application/__init__.py`
- Create: `wuziqi_detector/application/state.py`
- Create: `wuziqi_detector/application/view_state.py`
- Create: `tests/test_application_state.py`

- [ ] **Step 1: 写状态测试**

创建 `tests/test_application_state.py`：

```python
import numpy as np

from wuziqi_detector.application.state import ApplicationState, BoardState, RecommendationState
from wuziqi_detector.application.view_state import UiViewState
from wuziqi_detector.domain.model import BoardSnapshot, RecommendationResult
from wuziqi_detector.game_logic import BLACK


def test_application_state_defaults_are_empty_and_safe():
    state = ApplicationState.initial()

    assert state.board.current is None
    assert state.board.move_history == ()
    assert state.recommendation.in_progress is False
    assert state.auto_play.pending_move is None


def test_application_state_records_board_snapshot():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    snapshot = BoardSnapshot.from_board(board, [(7, 7, BLACK)])

    state = ApplicationState.initial().with_board(snapshot)

    assert state.board.current is not None
    assert state.board.current.board[7, 7] == BLACK
    assert state.board.move_history == ((7, 7, BLACK),)


def test_recommendation_state_discards_stale_result():
    current = RecommendationState(in_progress=True, request_id=3)
    stale = RecommendationResult(move=(7, 7), source="engine", status="engine")

    assert current.accept_result(request_id=2, result=stale) == current


def test_recommendation_state_accepts_current_result():
    current = RecommendationState(in_progress=True, request_id=3)
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    accepted = current.accept_result(request_id=3, result=result)

    assert accepted.in_progress is False
    assert accepted.result == result


def test_ui_view_state_is_display_only():
    view = UiViewState(status_text="检测成功", recommendation_text="第8行 第8列", busy=True)

    assert view.status_text == "检测成功"
    assert view.busy is True
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_application_state.py -q
```

Expected: 失败，提示 application 状态模块不存在。

- [ ] **Step 3: 实现状态模型**

创建 `wuziqi_detector/application/state.py`：

```python
from __future__ import annotations

from dataclasses import dataclass

from wuziqi_detector.domain.model import AutoPlayState, BoardSnapshot, RecommendationResult, ThinkingState


@dataclass(frozen=True)
class BoardState:
    current: BoardSnapshot | None = None
    move_history: tuple[tuple[int, int, int], ...] = ()

    @classmethod
    def from_snapshot(cls, snapshot: BoardSnapshot | None) -> "BoardState":
        if snapshot is None:
            return cls()
        return cls(current=snapshot, move_history=snapshot.move_history)


@dataclass(frozen=True)
class RecommendationState:
    in_progress: bool = False
    request_id: int = 0
    result: RecommendationResult | None = None
    pending_result: RecommendationResult | None = None

    def start_next(self) -> "RecommendationState":
        return RecommendationState(in_progress=True, request_id=self.request_id + 1)

    def accept_result(self, request_id: int, result: RecommendationResult) -> "RecommendationState":
        if request_id != self.request_id:
            return self
        return RecommendationState(in_progress=False, request_id=request_id, result=result)


@dataclass(frozen=True)
class CaptureState:
    tracked_region_rect: tuple[int, int, int, int] | None = None
    tracked_region_logical_size: tuple[int, int] | None = None
    last_capture_scaled_rect: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class ApplicationState:
    board: BoardState
    recommendation: RecommendationState
    thinking: ThinkingState
    auto_play: AutoPlayState
    capture: CaptureState

    @classmethod
    def initial(cls) -> "ApplicationState":
        return cls(
            board=BoardState(),
            recommendation=RecommendationState(),
            thinking=ThinkingState(),
            auto_play=AutoPlayState(),
            capture=CaptureState(),
        )

    def with_board(self, snapshot: BoardSnapshot | None) -> "ApplicationState":
        return ApplicationState(
            board=BoardState.from_snapshot(snapshot),
            recommendation=self.recommendation,
            thinking=self.thinking,
            auto_play=self.auto_play,
            capture=self.capture,
        )
```

创建 `wuziqi_detector/application/view_state.py`：

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UiViewState:
    status_text: str = ""
    recommendation_text: str = ""
    recommendation_source: str = "无"
    busy: bool = False
    thinking_text: str = "思考：空闲"
```

创建 `wuziqi_detector/application/__init__.py`：

```python
from .state import ApplicationState, BoardState, CaptureState, RecommendationState
from .view_state import UiViewState

__all__ = [
    "ApplicationState",
    "BoardState",
    "CaptureState",
    "RecommendationState",
    "UiViewState",
]
```

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_application_state.py tests/test_domain_model.py tests/test_architecture_boundaries.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: model application state
```

---

## Task 06: 创建命令模型和最小 ApplicationKernel

**Subagent mission:** 建立 `ApplicationKernel.handle(command)` 的最小可测试骨架，不接入 UI。

**Can run in parallel:** 否，依赖 Task 03 和 Task 05。

**Read first:**

- `wuziqi_detector/application/state.py`
- `wuziqi_detector/domain/events.py`

**Files:**

- Create: `wuziqi_detector/application/commands.py`
- Create: `wuziqi_detector/application/kernel.py`
- Modify: `wuziqi_detector/application/__init__.py`
- Create: `tests/test_application_kernel.py`

- [ ] **Step 1: 写内核测试**

创建 `tests/test_application_kernel.py`：

```python
import numpy as np

from wuziqi_detector.application.commands import (
    AcceptRecommendationCommand,
    ObserveBoardCommand,
    StartRecommendationCommand,
)
from wuziqi_detector.application.kernel import ApplicationKernel
from wuziqi_detector.domain.model import DetectionSnapshot, RecommendationResult
from wuziqi_detector.game_logic import BLACK


def test_kernel_starts_recommendation_and_emits_event():
    kernel = ApplicationKernel.initial()

    update = kernel.handle(StartRecommendationCommand(reason="own_turn"))

    assert kernel.state.recommendation.in_progress is True
    assert kernel.state.recommendation.request_id == 1
    assert update.events[0].request_id == 1
    assert update.events[0].reason == "own_turn"


def test_kernel_discards_stale_recommendation_result():
    kernel = ApplicationKernel.initial()
    kernel.handle(StartRecommendationCommand(reason="own_turn"))
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    update = kernel.handle(AcceptRecommendationCommand(request_id=0, result=result))

    assert kernel.state.recommendation.in_progress is True
    assert kernel.state.recommendation.result is None
    assert update.events == ()


def test_kernel_accepts_current_recommendation_result():
    kernel = ApplicationKernel.initial()
    kernel.handle(StartRecommendationCommand(reason="own_turn"))
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    update = kernel.handle(AcceptRecommendationCommand(request_id=1, result=result))

    assert kernel.state.recommendation.in_progress is False
    assert kernel.state.recommendation.result == result
    assert update.events[0].request_id == 1


def test_kernel_observe_board_updates_board_state():
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = BLACK
    snapshot = DetectionSnapshot.from_observation(
        found=True,
        stones=stones,
        confidence=None,
        unknown_mask=None,
        method="fake",
    )
    kernel = ApplicationKernel.initial()

    update = kernel.handle(ObserveBoardCommand(snapshot=snapshot, own_color=BLACK))

    assert kernel.state.board.current is not None
    assert kernel.state.board.current.board[7, 7] == BLACK
    assert update.view.status_text == "检测成功"
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_application_kernel.py -q
```

Expected: 失败，提示命令或内核不存在。

- [ ] **Step 3: 实现命令和内核**

创建 `wuziqi_detector/application/commands.py`：

```python
from __future__ import annotations

from dataclasses import dataclass

from wuziqi_detector.domain.model import DetectionSnapshot, RecommendationResult


@dataclass(frozen=True)
class StartRecommendationCommand:
    reason: str


@dataclass(frozen=True)
class AcceptRecommendationCommand:
    request_id: int
    result: RecommendationResult


@dataclass(frozen=True)
class ObserveBoardCommand:
    snapshot: DetectionSnapshot
    own_color: int


ApplicationCommand = StartRecommendationCommand | AcceptRecommendationCommand | ObserveBoardCommand
```

创建 `wuziqi_detector/application/kernel.py`：

```python
from __future__ import annotations

from dataclasses import dataclass

from wuziqi_detector.application.commands import (
    AcceptRecommendationCommand,
    ApplicationCommand,
    ObserveBoardCommand,
    StartRecommendationCommand,
)
from wuziqi_detector.application.effects import ClickBoardPoint, StartEngineAnalysis
from wuziqi_detector.application.state import ApplicationState
from wuziqi_detector.application.view_state import UiViewState
from wuziqi_detector.domain.events import BoardDetected, RecommendationFinished, RecommendationStarted
from wuziqi_detector.domain.model import BoardSnapshot


@dataclass(frozen=True)
class KernelUpdate:
    state: ApplicationState
    view: UiViewState
    events: tuple[object, ...] = ()
    effects: tuple[StartEngineAnalysis | ClickBoardPoint | object, ...] = ()


class ApplicationKernel:
    def __init__(self, initial_state: ApplicationState | None = None):
        self._state = initial_state or ApplicationState.initial()

    @classmethod
    def initial(cls) -> "ApplicationKernel":
        return cls(ApplicationState.initial())

    @property
    def state(self) -> ApplicationState:
        return self._state

    def handle(self, command: ApplicationCommand) -> KernelUpdate:
        if isinstance(command, StartRecommendationCommand):
            recommendation = self._state.recommendation.start_next()
            self._state = ApplicationState(
                board=self._state.board,
                recommendation=recommendation,
                thinking=self._state.thinking,
                auto_play=self._state.auto_play,
                capture=self._state.capture,
            )
            event = RecommendationStarted(request_id=recommendation.request_id, reason=command.reason)
            return KernelUpdate(state=self._state, view=UiViewState(thinking_text="思考中"), events=(event,))

        if isinstance(command, AcceptRecommendationCommand):
            before = self._state.recommendation
            recommendation = before.accept_result(command.request_id, command.result)
            self._state = ApplicationState(
                board=self._state.board,
                recommendation=recommendation,
                thinking=self._state.thinking,
                auto_play=self._state.auto_play,
                capture=self._state.capture,
            )
            if recommendation is before:
                return KernelUpdate(state=self._state, view=UiViewState(), events=())
            event = RecommendationFinished(request_id=command.request_id, result=command.result)
            return KernelUpdate(state=self._state, view=UiViewState(recommendation_text=str(command.result.move)), events=(event,))

        if isinstance(command, ObserveBoardCommand):
            if command.snapshot.found and command.snapshot.stones is not None:
                board = BoardSnapshot.from_board(command.snapshot.stones)
                self._state = self._state.with_board(board)
                status = "检测成功"
            else:
                status = "未检测到完整 15x15 棋盘"
            event = BoardDetected(found=command.snapshot.found, method=command.snapshot.method)
            return KernelUpdate(state=self._state, view=UiViewState(status_text=status), events=(event,))

        raise TypeError(f"unsupported command: {type(command)!r}")
```

更新 `wuziqi_detector/application/__init__.py`，加入：

```python
from .commands import AcceptRecommendationCommand, ObserveBoardCommand, StartRecommendationCommand
from .kernel import ApplicationKernel, KernelUpdate
```

并把这些名称加入 `__all__`。

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_application_kernel.py tests/test_application_state.py tests/test_domain_events.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: add minimal application kernel
```

交接摘要必须说明：这是最小内核骨架，还没有接入 `app.py`。

---

## Task 07: 创建视觉 observation 到 DetectionSnapshot 的映射服务

**Subagent mission:** 把现有 `_observation_to_detection_result` 的一部分概念独立成服务，后续视觉适配器和内核都能复用。

**Can run in parallel:** 是，可在 Task 04 后执行；不要修改 `app.py`。

**Read first:**

- `app.py` 的 `_observation_to_detection_result`
- `wuziqi_detector/vision/observation.py`

**Files:**

- Create: `wuziqi_detector/services/__init__.py`
- Create: `wuziqi_detector/services/vision/__init__.py`
- Create: `wuziqi_detector/services/vision/state_mapper.py`
- Create: `tests/test_vision_state_mapper.py`

- [ ] **Step 1: 写测试**

创建 `tests/test_vision_state_mapper.py`：

```python
import numpy as np

from wuziqi_detector.services.vision.state_mapper import detection_snapshot_from_observation


class FakeObservation:
    def __init__(self):
        self.found = True
        self.stones = np.zeros((15, 15), dtype=np.uint8)
        self.confidence = np.ones((15, 15), dtype=np.float32)
        self.unknown_mask = np.zeros((15, 15), dtype=bool)
        self.method = "fake-method"


def test_detection_snapshot_from_observation_copies_arrays():
    observation = FakeObservation()

    snapshot = detection_snapshot_from_observation(observation)
    observation.stones[0, 0] = 1
    observation.confidence[0, 0] = 0.0
    observation.unknown_mask[0, 0] = True

    assert snapshot.found is True
    assert snapshot.method == "fake-method"
    assert snapshot.stones[0, 0] == 0
    assert snapshot.confidence[0, 0] == 1.0
    assert snapshot.unknown_mask[0, 0] is False


def test_detection_snapshot_uses_source_when_method_is_missing():
    observation = FakeObservation()
    del observation.method
    observation.source = "vision-source"

    snapshot = detection_snapshot_from_observation(observation)

    assert snapshot.method == "vision-source"
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_vision_state_mapper.py -q
```

Expected: 失败，提示服务模块不存在。

- [ ] **Step 3: 实现服务**

创建 `wuziqi_detector/services/__init__.py`：

```python
__all__ = []
```

创建 `wuziqi_detector/services/vision/__init__.py`：

```python
from .state_mapper import detection_snapshot_from_observation

__all__ = ["detection_snapshot_from_observation"]
```

创建 `wuziqi_detector/services/vision/state_mapper.py`：

```python
from __future__ import annotations

from wuziqi_detector.domain.model import DetectionSnapshot


def detection_snapshot_from_observation(observation) -> DetectionSnapshot:
    method = getattr(observation, "method", None) or getattr(observation, "source", "vision")
    return DetectionSnapshot.from_observation(
        found=getattr(observation, "found", False),
        stones=getattr(observation, "stones", None),
        confidence=getattr(observation, "confidence", None),
        unknown_mask=getattr(observation, "unknown_mask", None),
        method=method,
    )
```

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_vision_state_mapper.py tests/test_architecture_boundaries.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: add vision state mapper service
```

---

## Task 08: 抽取 UI 文案格式化 helper

**Subagent mission:** 把 `format_move_sequence` 和 `format_analysis_summary` 从 `app.py` 搬到 UI view helper，`app.py` 保留兼容导出。

**Can run in parallel:** 否，修改 `app.py`，必须串行。

**Read first with CodeGraph:**

- `app.py` symbols `format_move_sequence`, `format_analysis_summary`
- `tests/test_app.py` 前 40 行

**Files:**

- Create: `wuziqi_detector/ui/__init__.py`
- Create: `wuziqi_detector/ui/view_model.py`
- Modify: `app.py`
- Modify: `tests/test_app.py` only if needed to add direct import coverage

- [ ] **Step 1: 新增直接测试**

在 `tests/test_app.py` 中保留原有 `from app import ...` 测试不动。新增测试函数：

```python
def test_view_model_formatters_match_app_compat_exports():
    from wuziqi_detector.ui.view_model import (
        format_analysis_summary as view_format_analysis_summary,
        format_move_sequence as view_format_move_sequence,
    )

    analysis = EngineAnalysis(
        move=(8, 6),
        lines=[EngineLine(depth="21-30", eval_text="-380", pv=[(8, 6), (9, 8)])],
        candidates=[(8, 6), (6, 7)],
    )

    assert view_format_move_sequence([(8, 6), (9, 8)]) == format_move_sequence([(8, 6), (9, 8)])
    assert view_format_analysis_summary(analysis) == format_analysis_summary(analysis)
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_view_model_formatters_match_app_compat_exports -q
```

Expected: 失败，提示 `wuziqi_detector.ui.view_model` 不存在。

- [ ] **Step 3: 创建新模块并保留兼容导出**

创建 `wuziqi_detector/ui/__init__.py`：

```python
__all__ = []
```

创建 `wuziqi_detector/ui/view_model.py`，从 `app.py` 复制 `format_move_sequence` 和 `format_analysis_summary` 的行为：

```python
from __future__ import annotations

from wuziqi_detector.engine import EngineAnalysis
from wuziqi_detector.game_logic import format_move


def format_move_sequence(moves, limit=5, separator=" -> "):
    shown = list(moves[:limit])
    text = separator.join(format_move(move) for move in shown)
    if len(moves) > limit:
        text += " ..."
    return text or "无"


def format_analysis_summary(analysis: EngineAnalysis | None) -> str:
    if analysis is None:
        return ""

    parts: list[str] = []
    if analysis.lines:
        latest = analysis.lines[0]
        parts.append(f"评估：{latest.eval_text}（深度 {latest.depth}）")
        if latest.pv:
            parts.append(f"主变：{format_move_sequence(latest.pv, limit=6)}")
    if analysis.candidates:
        parts.append(f"候选：{format_move_sequence(analysis.candidates, limit=5, separator='  ')}")
    return "\n".join(parts)
```

修改 `app.py`：

- 在 imports 处加入：

```python
from wuziqi_detector.ui.view_model import format_analysis_summary, format_move_sequence
```

- 删除或替换 `app.py` 中原有 `format_move_sequence` 与 `format_analysis_summary` 函数定义，确保 `from app import format_analysis_summary` 仍可导入新导入的同名符号。

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_format_move_sequence_uses_human_readable_board_coordinates tests/test_app.py::test_format_analysis_summary_shows_eval_pv_and_candidates tests/test_app.py::test_view_model_formatters_match_app_compat_exports -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: move UI formatting helpers
```

交接摘要必须说明：`app.py` 仍兼容导出两个 helper。

---

## Task 09: 抽取 Win32 点击适配器

**Subagent mission:** 将 ctypes 点击实现移动到 `adapters/win32_input.py`，`app.py` 保留兼容导出和 `_click_screen_point` 行为。

**Can run in parallel:** 否，修改 `app.py`，必须串行。

**Read first with CodeGraph:**

- `app.py` symbols `POINT`, `MOUSEINPUT`, `_INPUT_UNION`, `INPUT`
- `app.py` symbols `_activate_window_at_point`, `_send_mouse_button_event`, `click_screen_point`, `enable_windows_dpi_awareness`
- `tests/test_app.py` click tests around line 336

**Files:**

- Create: `wuziqi_detector/adapters/__init__.py`
- Create: `wuziqi_detector/adapters/win32_input.py`
- Modify: `app.py`
- Modify: `tests/test_app.py` only to add direct adapter coverage

- [ ] **Step 1: 新增直接适配器测试**

在 `tests/test_app.py` 中新增：

```python
def test_win32_input_adapter_exports_click_function():
    from wuziqi_detector.adapters import win32_input

    assert hasattr(win32_input, "click_screen_point")
    assert hasattr(win32_input, "enable_windows_dpi_awareness")
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_win32_input_adapter_exports_click_function -q
```

Expected: 失败，提示 adapter 模块不存在。

- [ ] **Step 3: 搬迁实现**

创建 `wuziqi_detector/adapters/__init__.py`：

```python
__all__ = []
```

创建 `wuziqi_detector/adapters/win32_input.py`：

- 从 `app.py` 复制以下常量、ctypes 类和函数，保持函数体行为不变：
  - `INPUT_MOUSE`
  - `MOUSEEVENTF_LEFTDOWN`
  - `MOUSEEVENTF_LEFTUP`
  - `HOVER_THEN_CLICK_DELAY_SECONDS`
  - `MOUSE_CLICK_HOLD_SECONDS`
  - `POINT`
  - `MOUSEINPUT`
  - `_INPUT_UNION`
  - `INPUT`
  - `_activate_window_at_point`
  - `_send_mouse_button_event`
  - `click_screen_point`
  - `enable_windows_dpi_awareness`
- 在新模块中加入所需 imports：`ctypes`、`logging`、`os`、`time`。
- 新模块 logger 使用 `logging.getLogger(__name__)`。

修改 `app.py`：

- 删除上面被搬迁的 ctypes 类和函数定义。
- 在 imports 处加入：

```python
from wuziqi_detector.adapters.win32_input import (
    INPUT,
    INPUT_MOUSE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEINPUT,
    POINT,
    click_screen_point,
    enable_windows_dpi_awareness,
)
```

- 如果测试仍引用 `_send_mouse_button_event` 或 `_activate_window_at_point`，也从 adapter 导入并兼容导出。

- [ ] **Step 4: 运行点击相关测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_click_screen_point_uses_selected_click_mode tests/test_app.py::test_click_screen_point_logs_selected_click_mode tests/test_app.py::test_click_screen_point_hover_then_click_activates_target_and_uses_send_input tests/test_app.py::test_click_screen_point_falls_back_to_mouse_event_when_send_input_is_unavailable tests/test_app.py::test_win32_input_adapter_exports_click_function -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: move Win32 input adapter
```

交接摘要必须列出是否保留 `_send_mouse_button_event` 和 `_activate_window_at_point` 兼容导出。

---

## Task 10: 创建自动落子策略服务

**Subagent mission:** 把“该不该自动落子”的判断抽成纯策略，不执行点击。

**Can run in parallel:** 是，依赖 Task 02；不要修改 `app.py`。

**Read first:**

- `app.py` symbols `_maybe_auto_play_recommendation`, `_is_own_turn`, `_release_auto_play_pending_if_observed`
- `tests/test_app.py` auto play tests around lines 456-669 and 1833-1869

**Files:**

- Create: `wuziqi_detector/services/auto_play/__init__.py`
- Create: `wuziqi_detector/services/auto_play/policy.py`
- Create: `tests/test_auto_play_policy.py`

- [ ] **Step 1: 写策略测试**

创建 `tests/test_auto_play_policy.py`：

```python
import numpy as np

from wuziqi_detector.domain.model import AutoPlayState, RecommendationResult
from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.services.auto_play.policy import AutoPlayPolicy


def test_policy_skips_when_disabled():
    policy = AutoPlayPolicy(enabled=False)
    board = np.zeros((15, 15), dtype=np.uint8)
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    decision = policy.decide(board=board, own_color=BLACK, result=result, state=AutoPlayState(), request_id=1)

    assert decision.should_click is False
    assert decision.reason == "disabled"


def test_policy_skips_when_recommendation_has_no_move():
    policy = AutoPlayPolicy(enabled=True)
    board = np.zeros((15, 15), dtype=np.uint8)
    result = RecommendationResult(move=None, source="none", status="fallback")

    decision = policy.decide(board=board, own_color=BLACK, result=result, state=AutoPlayState(), request_id=1)

    assert decision.should_click is False
    assert decision.reason == "no_move"


def test_policy_clicks_when_enabled_and_point_is_empty():
    policy = AutoPlayPolicy(enabled=True)
    board = np.zeros((15, 15), dtype=np.uint8)
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    decision = policy.decide(board=board, own_color=BLACK, result=result, state=AutoPlayState(), request_id=2)

    assert decision.should_click is True
    assert decision.move == (7, 7)
    assert decision.next_state.pending_move == (7, 7)
    assert decision.next_state.played_request_id == 2


def test_policy_skips_when_move_is_occupied():
    policy = AutoPlayPolicy(enabled=True)
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = WHITE
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    decision = policy.decide(board=board, own_color=BLACK, result=result, state=AutoPlayState(), request_id=2)

    assert decision.should_click is False
    assert decision.reason == "occupied"
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_auto_play_policy.py -q
```

Expected: 失败，提示策略模块不存在。

- [ ] **Step 3: 实现策略**

创建 `wuziqi_detector/services/auto_play/__init__.py`：

```python
from .policy import AutoPlayDecision, AutoPlayPolicy

__all__ = ["AutoPlayDecision", "AutoPlayPolicy"]
```

创建 `wuziqi_detector/services/auto_play/policy.py`：

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wuziqi_detector.domain.model import AutoPlayState, RecommendationResult


@dataclass(frozen=True)
class AutoPlayDecision:
    should_click: bool
    reason: str
    move: tuple[int, int] | None
    next_state: AutoPlayState


@dataclass(frozen=True)
class AutoPlayPolicy:
    enabled: bool

    def decide(
        self,
        *,
        board: np.ndarray,
        own_color: int,
        result: RecommendationResult,
        state: AutoPlayState,
        request_id: int,
    ) -> AutoPlayDecision:
        if not self.enabled:
            return AutoPlayDecision(False, "disabled", None, state)
        if result.move is None:
            return AutoPlayDecision(False, "no_move", None, state)
        row, col = result.move
        if not (0 <= row < board.shape[0] and 0 <= col < board.shape[1]):
            return AutoPlayDecision(False, "out_of_bounds", None, state)
        if board[row, col] != 0:
            return AutoPlayDecision(False, "occupied", None, state)
        next_state = AutoPlayState(pending_move=(row, col), played_request_id=request_id)
        return AutoPlayDecision(True, "ready", (row, col), next_state)
```

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_auto_play_policy.py tests/test_architecture_boundaries.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: add auto play policy service
```

---

## Task 11: 创建引擎适配器和工厂

**Subagent mission:** 把持久引擎获取逻辑隔离成 adapter，暂时不改 `_get_persistent_engine`。

**Can run in parallel:** 是，依赖 Task 04；不要修改 `app.py`。

**Read first:**

- `app.py` symbol `_get_persistent_engine`
- `wuziqi_detector/engine.py`
- `tests/test_engine.py`

**Files:**

- Create: `wuziqi_detector/adapters/engine_adapter.py`
- Create: `tests/test_engine_adapter.py`

- [ ] **Step 1: 写测试**

创建 `tests/test_engine_adapter.py`：

```python
from wuziqi_detector.adapters.engine_adapter import PersistentEngineFactory
from wuziqi_detector.engine import EngineSettings


class FakePersistentEngine:
    def __init__(self, path, timeout_ms, settings):
        self.path = path
        self.timeout_ms = timeout_ms
        self.settings = settings
        self.closed = False

    def close(self):
        self.closed = True


def test_factory_reuses_engine_for_same_path():
    factory = PersistentEngineFactory(engine_cls=FakePersistentEngine)

    first = factory.get("engine.exe", timeout_ms=1000, settings=EngineSettings(thread_num=1))
    second = factory.get("engine.exe", timeout_ms=2000, settings=EngineSettings(thread_num=2))

    assert first is second
    assert first.path == "engine.exe"


def test_factory_closes_old_engine_when_path_changes():
    factory = PersistentEngineFactory(engine_cls=FakePersistentEngine)
    first = factory.get("first.exe", timeout_ms=1000, settings=EngineSettings())

    second = factory.get("second.exe", timeout_ms=1000, settings=EngineSettings())

    assert first.closed is True
    assert second.path == "second.exe"


def test_factory_returns_none_for_missing_path():
    factory = PersistentEngineFactory(engine_cls=FakePersistentEngine)

    assert factory.get(None, timeout_ms=1000, settings=EngineSettings()) is None
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_engine_adapter.py -q
```

Expected: 失败，提示 adapter 模块不存在。

- [ ] **Step 3: 实现适配器**

创建 `wuziqi_detector/adapters/engine_adapter.py`：

```python
from __future__ import annotations

from pathlib import Path

from wuziqi_detector.engine import EngineSettings, PersistentGomocupEngine


class PersistentEngineFactory:
    def __init__(self, engine_cls=PersistentGomocupEngine):
        self._engine_cls = engine_cls
        self._engine_path: str | None = None
        self._engine = None

    def get(
        self,
        engine_path: str | Path | None,
        *,
        timeout_ms: int,
        settings: EngineSettings,
    ):
        if engine_path is None:
            return None
        path_text = str(engine_path)
        if self._engine is not None and self._engine_path == path_text:
            return self._engine
        self.close()
        self._engine_path = path_text
        self._engine = self._engine_cls(path_text, timeout_ms=timeout_ms, settings=settings)
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
        self._engine = None
        self._engine_path = None
```

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_engine_adapter.py tests/test_engine.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: add persistent engine adapter
```

---

## Task 12: 创建开局库适配器

**Subagent mission:** 包装 `_default_opening_book`、opening book 和 anti book 查询，减少推荐服务对 `app.py` 模块级缓存的依赖。

**Can run in parallel:** 是，依赖 Task 04；不要修改 `app.py`。

**Read first:**

- `app.py` symbols `_default_opening_book`, `_opening_book_move`, `_anti_book_blocks_move`
- `wuziqi_detector/opening_book.py`
- `tests/test_opening_book.py`

**Files:**

- Create: `wuziqi_detector/adapters/book_repository.py`
- Create: `tests/test_book_repository_adapter.py`

- [ ] **Step 1: 写测试**

创建 `tests/test_book_repository_adapter.py`：

```python
import numpy as np

from wuziqi_detector.adapters.book_repository import BookRepository
from wuziqi_detector.game_logic import BLACK


class FakeBook:
    def __init__(self):
        self.move = (7, 7)
        self.blocked = False

    def choose(self, board, own_color, move_history):
        return self.move

    def is_anti_move(self, move_history, move):
        return self.blocked


def test_book_repository_finds_opening_move():
    repo = BookRepository(book_factory=FakeBook)

    move = repo.find_move(np.zeros((15, 15), dtype=np.uint8), BLACK, ())

    assert move == (7, 7)


def test_book_repository_checks_anti_book():
    repo = BookRepository(book_factory=FakeBook)
    repo._book.blocked = True

    assert repo.blocks((), (7, 7)) is True
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_book_repository_adapter.py -q
```

Expected: 失败，提示 adapter 模块不存在。

- [ ] **Step 3: 实现适配器**

创建 `wuziqi_detector/adapters/book_repository.py`：

```python
from __future__ import annotations

from pathlib import Path

import numpy as np

from wuziqi_detector.opening_book import OpeningBook


class BookRepository:
    def __init__(self, book_factory=None, paths: tuple[Path, ...] | None = None):
        self._book_factory = book_factory or self._default_factory(paths)
        self._book = self._book_factory()

    @staticmethod
    def _default_factory(paths: tuple[Path, ...] | None):
        def load_book():
            book = OpeningBook()
            for path in paths or ():
                book.load(path)
            return book

        return load_book

    def find_move(
        self,
        board: np.ndarray,
        own_color: int,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None,
    ) -> tuple[int, int] | None:
        return self._book.choose(board, own_color, move_history)

    def blocks(
        self,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None,
        move: tuple[int, int] | None,
    ) -> bool:
        return self._book.is_anti_move(move_history, move)
```

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_book_repository_adapter.py tests/test_opening_book.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: add opening book repository adapter
```

---

## Task 13: 为毒手自检补直接测试

**Subagent mission:** 在搬迁 `_select_non_poisoned_engine_move` 前，用直接测试锁住关键分支。

**Can run in parallel:** 否，修改 `tests/test_app.py`，是 Task 14 的前置。

**Read first with CodeGraph:**

- `app.py` symbols `_select_non_poisoned_engine_move`, `_two_ply_candidate_result`, `_move_is_poisoned`
- `tests/test_app.py` recommendation tests from line 2380 onward

**Files:**

- Modify: `tests/test_app.py`

- [ ] **Step 1: 新增直接测试**

在 `tests/test_app.py` 推荐测试区域加入以下测试。直接使用该文件已有的 imports：`time` 当前未导入，需在文件顶部新增 `import time`；不要删除旧测试。

```python
def test_select_non_poisoned_engine_move_directly_keeps_safe_engine_move(monkeypatch):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.match_time_used_ms = 0
    board = np.zeros((15, 15), dtype=np.uint8)

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(move=(6, 6), lines=[EngineLine(depth="1", eval_text="0", pv=[])], candidates=[])

    monkeypatch.setattr(app, "_two_ply_candidate_result", lambda *args, **kwargs: (None, 12))

    move = app._select_non_poisoned_engine_move(
        board,
        WHITE,
        FakeEngine(),
        EngineSettings(),
        (7, 7),
        [(7, 7)],
        [],
        time.perf_counter() + 10,
    )

    assert move == (7, 7)


def test_select_non_poisoned_engine_move_directly_drops_forced_mate(monkeypatch):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.match_time_used_ms = 0
    board = np.zeros((15, 15), dtype=np.uint8)

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(move=(6, 6), lines=[EngineLine(depth="1", eval_text="+M3", pv=[])], candidates=[])

    move = app._select_non_poisoned_engine_move(
        board,
        WHITE,
        FakeEngine(),
        EngineSettings(),
        (7, 7),
        [(7, 7)],
        [],
        time.perf_counter() + 10,
        allow_expanded_poison_check=False,
    )

    assert move is None
```

- [ ] **Step 2: 运行新增测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_select_non_poisoned_engine_move_directly_keeps_safe_engine_move tests/test_app.py::test_select_non_poisoned_engine_move_directly_drops_forced_mate -q
```

Expected: 通过。若失败，说明测试与当前行为不一致；不要修改实现，先调整测试为当前行为的真实表达。

- [ ] **Step 3: 运行推荐相关测试**

Run:

```powershell
python -m pytest tests/test_app.py -k "compute_recommendation or select_non_poisoned" -q
```

Expected: 通过。

- [ ] **Step 4: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 5: 交接**

Commit message:

```text
test: cover poison guard selection directly
```

交接摘要必须说明：测试只锁当前行为，没有迁移实现。

---

## Task 14: 抽取毒手自检服务

**Subagent mission:** 把 `_select_non_poisoned_engine_move`、`_two_ply_candidate_result`、`_move_is_poisoned` 搬到 `services/recommendation/poison_guard.py`，`app.py` 保留薄包装方法。

**Can run in parallel:** 否，高风险，必须串行，依赖 Task 13。

**Read first with CodeGraph:**

- `app.py` symbols `_select_non_poisoned_engine_move`, `_two_ply_candidate_result`, `_move_is_poisoned`
- `app.py` module helpers `_analysis_*`, `_forced_*`, `_best_safe_candidate`, `_anti_book_blocks_move`
- `tests/test_app.py` recommendation tests

**Files:**

- Create: `wuziqi_detector/services/recommendation/__init__.py`
- Create: `wuziqi_detector/services/recommendation/poison_guard.py`
- Modify: `app.py`
- Modify: `tests/test_recommendation_poison_guard.py`

- [ ] **Step 1: 创建服务直接测试**

创建 `tests/test_recommendation_poison_guard.py`。先覆盖从 Task 13 中抽出的两个场景，但直接调用新服务函数。测试中的 fake engine 和 board 与 Task 13 保持一致。

Run:

```powershell
python -m pytest tests/test_recommendation_poison_guard.py -q
```

Expected: 失败，提示服务模块不存在。

- [ ] **Step 2: 搬迁函数**

创建 `wuziqi_detector/services/recommendation/__init__.py`：

```python
from .poison_guard import (
    move_is_poisoned,
    select_non_poisoned_engine_move,
    two_ply_candidate_result,
)

__all__ = [
    "move_is_poisoned",
    "select_non_poisoned_engine_move",
    "two_ply_candidate_result",
]
```

创建 `wuziqi_detector/services/recommendation/poison_guard.py`：

- 从 `app.py` 复制 `_two_ply_candidate_result`，改名为 `two_ply_candidate_result`。
- 从 `app.py` 复制 `_select_non_poisoned_engine_move`，改名为 `select_non_poisoned_engine_move`。
- 从 `app.py` 复制 `_move_is_poisoned`，改名为 `move_is_poisoned`。
- 把所有 `self.match_time_used_ms` 改为函数参数 `match_time_used_ms`。
- 把所有 `self._two_ply_candidate_result(...)` 改为 `two_ply_candidate_result(...)`。
- 所有被调用的 helper 先从 `app.py` import，保持行为不变；不要在本任务里继续搬 helper。
- 新函数签名必须显式接收旧方法需要的依赖，不读 `WuziqiDetectorApp`。

修改 `app.py`：

- import 新服务函数。
- 旧 `_two_ply_candidate_result` 方法改成一行薄包装，传入 `self.match_time_used_ms`。
- 旧 `_select_non_poisoned_engine_move` 方法改成薄包装，传入 `self.match_time_used_ms`。
- 旧 `_move_is_poisoned` 方法改成薄包装，传入 `self.match_time_used_ms`。

- [ ] **Step 3: 运行毒手和推荐测试**

Run:

```powershell
python -m pytest tests/test_recommendation_poison_guard.py tests/test_app.py -k "poison or compute_recommendation" -q
```

Expected: 通过。

- [ ] **Step 4: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 5: 交接**

Commit message:

```text
refactor: extract poison guard service
```

交接摘要必须列出：旧方法是否仍存在、服务函数是否还 import `app.py` helper、哪些 helper 留给后续任务。

---

## Task 15: 抽取推荐管线服务

**Subagent mission:** 把 `_compute_recommendation` 主干迁入 `services/recommendation/pipeline.py`，线程、队列、request_id 仍留在 `app.py`。

**Can run in parallel:** 否，高风险，依赖 Task 14。

**Read first with CodeGraph:**

- `app.py` symbol `_compute_recommendation`
- `app.py` symbol `_recommendation_worker`
- `tests/test_app.py` tests from `test_compute_recommendation_passes_move_history_to_engine` through think mode tests

**Files:**

- Create: `wuziqi_detector/services/recommendation/pipeline.py`
- Modify: `wuziqi_detector/services/recommendation/__init__.py`
- Modify: `app.py`
- Create: `tests/test_recommendation_pipeline.py`

- [ ] **Step 1: 创建服务 smoke 测试**

创建 `tests/test_recommendation_pipeline.py`，覆盖最小无引擎开局场景：

```python
import numpy as np

from wuziqi_detector.game_logic import BLACK
from wuziqi_detector.engine import EngineSettings
from wuziqi_detector.services.recommendation.pipeline import RecommendationContext, compute_recommendation


def test_compute_recommendation_uses_center_for_empty_black_board_without_engine():
    board = np.zeros((15, 15), dtype=np.uint8)
    context = RecommendationContext(
        board=board,
        own_color=BLACK,
        engine_path=None,
        settings=EngineSettings(),
        move_history=(),
        engine_factory=lambda _path: None,
        match_time_used_ms=0,
    )

    result = compute_recommendation(context)

    assert result.move == (7, 7)
    assert result.status == "opening_center"
```

Run:

```powershell
python -m pytest tests/test_recommendation_pipeline.py -q
```

Expected: 失败，提示 pipeline 模块不存在。

- [ ] **Step 2: 搬迁主干**

创建 `wuziqi_detector/services/recommendation/pipeline.py`：

- 定义 `RecommendationContext` dataclass，至少包含：
  - `board`
  - `own_color`
  - `engine_path`
  - `settings`
  - `move_history`
  - `engine_factory`
  - `match_time_used_ms`
  - `think_mode`
- 定义 `compute_recommendation(context) -> RecommendationResult`。
- 从 `app.py` 复制 `_compute_recommendation` 的内部逻辑，保持分支顺序。
- `_get_persistent_engine(engine_path)` 替换为 `context.engine_factory(engine_path)`。
- `self._select_non_poisoned_engine_move` 替换为 Task 14 的服务函数。
- `self._move_is_poisoned` 替换为 Task 14 的服务函数。
- `self._recommendation_source_text` 在本任务中可以作为 context 依赖函数传入，避免复制 UI 文案逻辑。

修改 `app.py`：

- `_compute_recommendation` 保留原签名。
- 旧方法构造 `RecommendationContext`，调用新 `compute_recommendation`。
- 把新 `RecommendationResult` 映射回旧 tuple 返回值，确保现有测试不需要一次性改完。

- [ ] **Step 3: 运行推荐测试**

Run:

```powershell
python -m pytest tests/test_recommendation_pipeline.py tests/test_app.py -k "compute_recommendation" -q
```

Expected: 通过。

- [ ] **Step 4: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 5: 交接**

Commit message:

```text
refactor: extract recommendation pipeline service
```

交接摘要必须说明：线程和队列仍在 `app.py`，推荐 tuple 兼容层仍存在。

---

## Task 16: 为棋盘同步抽取决策模型

**Subagent mission:** 在搬迁同步逻辑前，建立 `BoardSyncDecision` 数据模型和直接测试，不移动 `_handle_detection_while_thinking`。

**Can run in parallel:** 否，高风险同步区前置任务。

**Read first with CodeGraph:**

- `app.py` symbols `_handle_detection_while_thinking`, `_try_fast_move_sync`, `_apply_board_change`
- `wuziqi_detector/board_tracker.py`
- `tests/test_board_tracker.py`
- `tests/test_app.py` sync tests around lines 669-1629

**Files:**

- Create: `wuziqi_detector/services/sync/__init__.py`
- Create: `wuziqi_detector/services/sync/board_sync.py`
- Create: `tests/test_board_sync_service.py`

- [ ] **Step 1: 写同步决策模型测试**

创建 `tests/test_board_sync_service.py`：

```python
from wuziqi_detector.services.sync.board_sync import BoardSyncDecision


def test_board_sync_decision_can_hold_accept_result():
    decision = BoardSyncDecision.accept(reason="normal_move", move=(7, 7), should_cancel_recommendation=True)

    assert decision.accepted is True
    assert decision.reason == "normal_move"
    assert decision.move == (7, 7)
    assert decision.should_cancel_recommendation is True


def test_board_sync_decision_can_hold_wait_result():
    decision = BoardSyncDecision.wait(reason="waiting_pending_move")

    assert decision.accepted is False
    assert decision.reason == "waiting_pending_move"
    assert decision.should_cancel_recommendation is False
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_board_sync_service.py -q
```

Expected: 失败，提示同步服务模块不存在。

- [ ] **Step 3: 实现决策模型**

创建 `wuziqi_detector/services/sync/__init__.py`：

```python
from .board_sync import BoardSyncDecision

__all__ = ["BoardSyncDecision"]
```

创建 `wuziqi_detector/services/sync/board_sync.py`：

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoardSyncDecision:
    accepted: bool
    reason: str
    move: tuple[int, int] | None = None
    should_cancel_recommendation: bool = False
    should_reset_vision_lock: bool = False
    should_retry_pending_auto_play: bool = False

    @classmethod
    def accept(
        cls,
        *,
        reason: str,
        move: tuple[int, int] | None = None,
        should_cancel_recommendation: bool = False,
    ) -> "BoardSyncDecision":
        return cls(
            accepted=True,
            reason=reason,
            move=move,
            should_cancel_recommendation=should_cancel_recommendation,
        )

    @classmethod
    def wait(
        cls,
        *,
        reason: str,
        should_reset_vision_lock: bool = False,
        should_retry_pending_auto_play: bool = False,
    ) -> "BoardSyncDecision":
        return cls(
            accepted=False,
            reason=reason,
            should_reset_vision_lock=should_reset_vision_lock,
            should_retry_pending_auto_play=should_retry_pending_auto_play,
        )
```

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_board_sync_service.py tests/test_architecture_boundaries.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: add board sync decision model
```

---

## Task 17: 抽取棋盘同步纯判定 helper

**Subagent mission:** 只搬 `_expected_next_color`、`_is_opponent_move_during_own_turn`、`_is_missed_own_move_then_opponent_reply`、`_thinking_change_signature`、`_is_stable_eligible_thinking_change` 这类判定 helper，不搬状态写入。

**Can run in parallel:** 否，修改 `app.py`，高风险同步区。

**Read first with CodeGraph:**

- `app.py` symbols listed in Subagent mission
- `tests/test_app.py` thinking/sync tests

**Files:**

- Modify: `wuziqi_detector/services/sync/board_sync.py`
- Modify: `app.py`
- Modify: `tests/test_board_sync_service.py`

- [ ] **Step 1: 为每个 helper 增加直接测试**

在 `tests/test_board_sync_service.py` 增加直接测试，至少覆盖：

- 空棋盘 next color 为黑。
- 黑子一枚后 next color 为白。
- thinking signature 对同一棋盘和 change 返回稳定值。
- 不稳定 change 返回 False。

Run:

```powershell
python -m pytest tests/test_board_sync_service.py -q
```

Expected: 新测试失败，提示函数不存在。

- [ ] **Step 2: 搬迁 helper**

在 `wuziqi_detector/services/sync/board_sync.py` 中实现以下函数：

- `expected_next_color(board) -> int`
- `is_opponent_move_during_own_turn(change, own_color) -> bool`
- `is_missed_own_move_then_opponent_reply(change, own_color) -> bool`
- `thinking_change_signature(board, change)`
- `is_stable_eligible_thinking_change(change, board, own_color) -> bool`

实现方式：从 `app.py` 对应方法复制逻辑，去掉 `self`，需要的常量从 `app.py` 或更底层模块导入。不要搬 `_handle_detection_while_thinking`。

修改 `app.py` 对应旧方法为薄包装，调用新函数。

- [ ] **Step 3: 运行同步相关测试**

Run:

```powershell
python -m pytest tests/test_board_sync_service.py tests/test_board_tracker.py tests/test_app.py -k "update_recommendation or thinking or board_sync" -q
```

Expected: 通过。

- [ ] **Step 4: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 5: 交接**

Commit message:

```text
refactor: extract board sync predicate helpers
```

交接摘要必须说明：状态写入仍在 `app.py`，只搬了纯判定 helper。

---

## Task 18: 抽取思考期间棋盘同步服务

**Subagent mission:** 把 `_handle_detection_while_thinking` 的判定流程逐步移入 `BoardSyncService`，但 UI 状态提交仍由 `app.py` 包装层执行。

**Can run in parallel:** 否，最高风险任务，依赖 Task 16 和 Task 17。

**Read first with CodeGraph:**

- `app.py` symbol `_handle_detection_while_thinking`
- `app.py` symbols `_preview_tracker_update`, `_log_auto_play_sync_tracker`, `_retry_pending_auto_play`, `_apply_board_change`
- `tests/test_app.py` tests from `test_update_recommendation_retries_pending_auto_move_while_thinking_when_view_recovers_without_it` through `test_update_recommendation_discards_held_result_when_trusted_board_changed_and_recomputes`

**Files:**

- Modify: `wuziqi_detector/services/sync/board_sync.py`
- Modify: `app.py`
- Modify: `tests/test_board_sync_service.py`

- [ ] **Step 1: 增加服务级测试**

在 `tests/test_board_sync_service.py` 增加服务测试，覆盖三种结果：

- observation 与 thinking snapshot 相同，返回 `accepted=False` 且 reason 为 `matches_thinking_snapshot`。
- tracker_update 未接受，返回 wait decision，保留 tracker reason。
- 稳定合法变化，返回 accept decision。

测试可以使用小型 fake tracker update 对象，不依赖 Tk。

Run:

```powershell
python -m pytest tests/test_board_sync_service.py -q
```

Expected: 新测试失败，提示服务函数不存在。

- [ ] **Step 2: 实现服务函数**

在 `wuziqi_detector/services/sync/board_sync.py` 中添加：

```python
def decide_thinking_board_observation(...):
    ...
```

函数输入必须显式包含：

- 当前 detection stones。
- thinking snapshot。
- tracker preview update。
- stable candidate signature/count。
- own color。

函数输出 `BoardSyncDecision` 和新的 stable candidate 状态。不要在服务里调用 `_cancel_recommendation`、`_reset_vision_lock`、`_retry_pending_auto_play`、`status_var.set`。

- [ ] **Step 3: `app.py` 包装层接入**

修改 `_handle_detection_while_thinking`：

- 保留方法名和外部行为。
- 前半部分调用 `decide_thinking_board_observation` 获取决策。
- 根据决策执行现有副作用：标记 untrusted、更新 `last_state_detection_result`、取消推荐、重置视觉锁、释放 pending move、应用 board change。
- 不改变日志语义和用户可见文案。

- [ ] **Step 4: 运行高风险同步测试**

Run:

```powershell
python -m pytest tests/test_board_sync_service.py tests/test_board_tracker.py tests/test_app.py::test_update_recommendation_retries_pending_auto_move_while_thinking_when_view_recovers_without_it tests/test_app.py::test_update_recommendation_syncs_pending_auto_move_while_thinking_when_it_appears tests/test_app.py::test_update_recommendation_ignores_transient_board_change_while_thinking tests/test_app.py::test_update_recommendation_fast_syncs_opponent_move_while_thinking tests/test_app.py::test_update_recommendation_keeps_search_when_detection_matches_thinking_snapshot tests/test_app.py::test_update_recommendation_holds_repeated_board_change_while_thinking tests/test_app.py::test_update_recommendation_ignores_low_confidence_change_while_thinking tests/test_app.py::test_update_recommendation_marks_visual_untrusted_while_thinking_on_rejected_preview tests/test_app.py::test_update_recommendation_resets_vision_lock_on_relock_while_thinking tests/test_app.py::test_finish_recommendation_ignores_result_with_pending_board_sync tests/test_app.py::test_finish_recommendation_holds_result_after_untrusted_visual_frame tests/test_app.py::test_update_recommendation_accepts_held_result_when_trusted_board_matches_snapshot tests/test_app.py::test_update_recommendation_discards_held_result_when_trusted_board_changed_and_recomputes -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: extract thinking board sync decision
```

交接摘要必须列出：哪些副作用仍在 `app.py`，哪些判定已进入服务。

---

## Task 19: 将 ApplicationKernel 作为只读镜像接入 app.py

**Subagent mission:** 在 `WuziqiDetectorApp` 中创建 `ApplicationKernel`，先只做状态镜像，不改变 UI 行为。

**Can run in parallel:** 否，修改 `app.py`，依赖 Task 06。

**Read first with CodeGraph:**

- `app.py` symbols `__init__`, `_reset_board_tracker`, `_apply_board_change`, `_finish_recommendation`
- `tests/test_app.py` initialization and recommendation tests

**Files:**

- Modify: `app.py`
- Modify: `tests/test_app.py`

- [ ] **Step 1: 新增镜像测试**

在 `tests/test_app.py` 增加：

```python
def test_app_can_initialize_application_kernel_without_tk_runtime():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)

    app._init_application_kernel()

    assert app.application_kernel.state.board.current is None
    assert app.application_kernel.state.recommendation.in_progress is False
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_app_can_initialize_application_kernel_without_tk_runtime -q
```

Expected: 失败，提示 `_init_application_kernel` 不存在。

- [ ] **Step 3: 接入内核**

修改 `app.py`：

- import `ApplicationKernel`。
- 在 `WuziqiDetectorApp.__init__` 中初始化旧状态后、`_build_ui()` 前调用 `self._init_application_kernel()`。
- 新增方法：

```python
def _init_application_kernel(self):
    self.application_kernel = ApplicationKernel.initial()
```

此任务不要让旧流程依赖内核状态。

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_app_can_initialize_application_kernel_without_tk_runtime tests/test_application_kernel.py -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: attach application kernel mirror
```

交接摘要必须说明：内核只是镜像入口，旧行为未切换。

---

## Task 20: 将推荐完成事件同步到 ApplicationKernel

**Subagent mission:** 让 `_start_recommendation` 和 `_finish_recommendation` 同步更新内核推荐状态，但仍保留旧属性作为 UI 真相。

**Can run in parallel:** 否，修改 `app.py`，依赖 Task 19。

**Read first with CodeGraph:**

- `app.py` symbols `_start_recommendation`, `_finish_recommendation`, `_accept_finished_recommendation`, `_poll_recommendation_results`
- `tests/test_app.py` recommendation completion tests

**Files:**

- Modify: `app.py`
- Modify: `tests/test_app.py`

- [ ] **Step 1: 新增同步测试**

在 `tests/test_app.py` 增加：

```python
def test_finish_recommendation_updates_application_kernel_result():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._init_application_kernel()
    app.recommendation_request_id = 1
    app.recommendation_in_progress = True
    app.recommended_move = None
    app.recommendation_source = "无"
    app.recommendation_note = ""
    app.candidate_moves = []
    app.engine_analysis = None
    app.pending_recommendation = None
    app.pending_finished_recommendation = None
    app.auto_play_enabled_var = type("Var", (), {"get": lambda self: False})()
    app.auto_play_pending_move = None
    app.auto_played_request_id = None
    app.previous_board = np.zeros((15, 15), dtype=np.uint8)
    app._stop_thinking_progress = lambda *args, **kwargs: None
    app.refresh_preview = lambda: None

    result = ((7, 7), "engine", "engine", [], (7, 7), [], None, 1)

    app._finish_recommendation(result)

    assert app.application_kernel.state.recommendation.result.move == (7, 7)
```

如果 `_finish_recommendation` 当前 result tuple 形状不同，以当前测试文件中已有调用为准调整 tuple，不改生产逻辑。

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_finish_recommendation_updates_application_kernel_result -q
```

Expected: 失败，内核未更新。

- [ ] **Step 3: 同步内核**

修改 `app.py`：

- `_start_recommendation` 中，在旧 request_id 增加后调用：

```python
self.application_kernel.handle(StartRecommendationCommand(reason=note))
```

- `_finish_recommendation` 接受当前 request 时，把旧 tuple 映射为 `RecommendationResult`，调用：

```python
self.application_kernel.handle(AcceptRecommendationCommand(request_id=request_id, result=domain_result))
```

- 保留旧属性更新顺序，确保 UI 行为不变。

- [ ] **Step 4: 运行推荐完成测试**

Run:

```powershell
python -m pytest tests/test_app.py -k "finish_recommendation or start_recommendation or kernel" -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: mirror recommendation state into kernel
```

交接摘要必须说明：旧 UI 属性仍是显示来源，内核已开始同步推荐状态。

---

## Task 21: 将棋盘观察同步到 ApplicationKernel

**Subagent mission:** 在检测/同步成功后，把可信棋盘镜像到内核状态，旧 `previous_board` 仍保留。

**Can run in parallel:** 否，修改 `app.py`，依赖 Task 19。

**Read first with CodeGraph:**

- `app.py` symbols `_accept_tracker_update`, `_apply_board_change`, `_detect_loaded_image`
- `tests/test_app.py` sync tests

**Files:**

- Modify: `app.py`
- Modify: `tests/test_app.py`

- [ ] **Step 1: 新增镜像测试**

在 `tests/test_app.py` 增加：

```python
def test_apply_board_change_updates_application_kernel_board_snapshot():
    from wuziqi_detector.game_logic import BoardChange, BoardDiff

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._init_application_kernel()
    app.previous_board = None
    app.move_history = []
    app.board_tracker = BoardTracker(stable_move_frames=1)
    app.recommended_move = None
    app.recommendation_note = ""
    app.recommendation_source = ""
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    app.auto_play_pending_move = None
    app._start_recommendation = lambda *args, **kwargs: None
    app._sync_board_tracker_from_app = lambda: None

    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    change = BoardChange(
        kind="normal_opponent_move",
        move=(7, 7),
        diff=BoardDiff(added=[(7, 7, BLACK)], removed=[]),
    )

    app._apply_board_change(board, change, WHITE)

    snapshot = app.application_kernel.state.board.current
    assert snapshot is not None
    assert snapshot.board[7, 7] == BLACK
    assert snapshot.move_history[-1] == (7, 7, BLACK)
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_apply_board_change_updates_application_kernel_board_snapshot -q
```

Expected: 失败，内核棋盘未更新。

- [ ] **Step 3: 同步内核棋盘**

修改 `app.py`：

- 在 `_apply_board_change` 成功更新 `previous_board` 和 `move_history` 后，创建 `BoardSnapshot.from_board(board, self.move_history)`。
- 调用 `self.application_kernel.handle(ObserveBoardCommand(...))` 或直接使用内核状态更新方法。优先走命令。
- 不改变 `_apply_board_change` 对推荐重启、状态文案、tracker 同步的旧行为。

- [ ] **Step 4: 运行同步测试**

Run:

```powershell
python -m pytest tests/test_app.py -k "update_recommendation or apply_board_change or kernel" -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 交接**

Commit message:

```text
refactor: mirror board state into kernel
```

交接摘要必须说明：`previous_board` 和 `move_history` 仍保留，内核是同步镜像。

---

## Task 22: 抽取设置弹窗

**Subagent mission:** 将 `_open_settings_dialog` 搬到 `wuziqi_detector/ui/settings_dialog.py`，`app.py` 保留方法委托。

**Can run in parallel:** 否，修改 UI 和 `app.py`，需人工 smoke。

**Read first with CodeGraph:**

- `app.py` symbol `_open_settings_dialog`
- `tests/test_app.py` `test_settings_dialog_exposes_click_mode_switch`

**Files:**

- Create: `wuziqi_detector/ui/settings_dialog.py`
- Modify: `app.py`
- Modify: `tests/test_app.py` only if direct import coverage is added

- [ ] **Step 1: 新增导入测试**

在 `tests/test_app.py` 增加：

```python
def test_settings_dialog_module_exports_open_function():
    from wuziqi_detector.ui.settings_dialog import open_settings_dialog

    assert callable(open_settings_dialog)
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_settings_dialog_module_exports_open_function -q
```

Expected: 失败，模块不存在。

- [ ] **Step 3: 搬迁弹窗**

创建 `wuziqi_detector/ui/settings_dialog.py`：

- 定义 `open_settings_dialog(app)`。
- 从 `app.py` 的 `_open_settings_dialog` 复制函数体到该函数。
- 函数体中原来的 `self` 改为 `app`。
- 所有 Tk imports 放在新模块。

修改 `app.py`：

- import `open_settings_dialog`。
- `_open_settings_dialog(self)` 改为：

```python
def _open_settings_dialog(self):
    return open_settings_dialog(self)
```

- [ ] **Step 4: 运行 UI 相关测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_settings_dialog_exposes_click_mode_switch tests/test_app.py::test_settings_dialog_module_exports_open_function -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 手动 smoke**

Run:

```powershell
python app.py
```

Expected:

- 应用窗口能打开。
- 点击“设置”弹出设置窗口。
- 落子方式、思考模式、线程、Hash、候选范围控件可见。
- 关闭设置窗口无异常。

- [ ] **Step 7: 交接**

Commit message:

```text
refactor: move settings dialog to ui module
```

---

## Task 23: 抽取 overlay UI

**Subagent mission:** 将 `ScreenSelectionOverlay` 和 `BoardQuadCalibrationOverlay` 搬到 `wuziqi_detector/ui/overlays.py`。

**Can run in parallel:** 否，修改 UI 和 `app.py`，需人工 smoke。

**Read first with CodeGraph:**

- `app.py` symbols `ScreenSelectionOverlay`, `BoardQuadCalibrationOverlay`, `_open_screen_selection_overlay`, `_open_board_quad_calibration_overlay`

**Files:**

- Create: `wuziqi_detector/ui/overlays.py`
- Modify: `app.py`
- Create or modify: `tests/test_app.py`

- [ ] **Step 1: 新增导入测试**

在 `tests/test_app.py` 增加：

```python
def test_overlay_module_exports_overlay_classes():
    from wuziqi_detector.ui.overlays import BoardQuadCalibrationOverlay, ScreenSelectionOverlay

    assert ScreenSelectionOverlay.__name__ == "ScreenSelectionOverlay"
    assert BoardQuadCalibrationOverlay.__name__ == "BoardQuadCalibrationOverlay"
```

- [ ] **Step 2: 运行失败测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_overlay_module_exports_overlay_classes -q
```

Expected: 失败，模块不存在。

- [ ] **Step 3: 搬迁 overlay**

创建 `wuziqi_detector/ui/overlays.py`：

- 从 `app.py` 复制 `ScreenSelectionOverlay` 和 `BoardQuadCalibrationOverlay` 类。
- 新模块导入 `tkinter as tk`。
- 保持类名、构造参数和事件绑定不变。

修改 `app.py`：

- import 两个类。
- 删除旧类定义，保留同名导入符号，确保 `from app import ScreenSelectionOverlay` 如果存在仍可工作。

- [ ] **Step 4: 运行测试**

Run:

```powershell
python -m pytest tests/test_app.py::test_overlay_module_exports_overlay_classes tests/test_app.py::test_detect_current_image_restarts_saved_screen_region_after_stop tests/test_app.py::test_save_board_quad_calibration_resets_sync_and_restarts_calibrated_tracking -q
```

Expected: 通过。

- [ ] **Step 5: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 6: 手动 smoke**

Run:

```powershell
python app.py
```

Expected:

- “框选屏幕区域”可以打开 overlay。
- 棋盘四点标定 overlay 可以接收点击。
- 关闭 overlay 不影响主窗口。

- [ ] **Step 7: 交接**

Commit message:

```text
refactor: move screen overlays to ui module
```

---

## Task 24: 迁移业务测试出 test_app 的第一批

**Subagent mission:** 将已经有新模块承接的测试复制到新测试文件，先不删除 `test_app.py` 旧测试。

**Can run in parallel:** 否，依赖 Task 08、10、14、15、16、17 中已完成的模块。

**Read first:**

- `tests/test_app.py`
- 新增的 `tests/test_*` 文件

**Files:**

- Modify: `tests/test_recommendation_poison_guard.py`
- Modify: `tests/test_recommendation_pipeline.py`
- Modify: `tests/test_auto_play_policy.py`
- Modify: `tests/test_board_sync_service.py`
- Do not delete from `tests/test_app.py` in this task

- [ ] **Step 1: 复制业务测试到服务测试**

从 `tests/test_app.py` 中选择已经能直接调用服务的用例，复制到对应服务测试文件：

- 毒手自检分支复制到 `tests/test_recommendation_poison_guard.py`。
- 推荐开局、反谱、引擎 fallback 分支复制到 `tests/test_recommendation_pipeline.py`。
- 自动落子 pending/disabled/no move 分支复制到 `tests/test_auto_play_policy.py`。
- thinking/sync 判定分支复制到 `tests/test_board_sync_service.py`。

复制时断言业务结果，不断言 Tk 控件。

- [ ] **Step 2: 运行新服务测试**

Run:

```powershell
python -m pytest tests/test_recommendation_poison_guard.py tests/test_recommendation_pipeline.py tests/test_auto_play_policy.py tests/test_board_sync_service.py -q
```

Expected: 通过。

- [ ] **Step 3: 运行旧 app 测试**

Run:

```powershell
python -m pytest tests/test_app.py -q
```

Expected: 通过。

- [ ] **Step 4: 全量回归**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 5: 交接**

Commit message:

```text
test: duplicate business coverage into service tests
```

交接摘要必须列出复制了哪些测试类别，并明确 `test_app.py` 还未删减。

---

## Task 25: 收尾审计和下一轮拆分建议

**Subagent mission:** 不改业务逻辑，审计当前阶段成果，生成下一轮可执行任务建议。

**Can run in parallel:** 否，最后执行。

**Read first:**

- `docs/superpowers/specs/2026-06-22-core-application-kernel-design.md`
- 本计划
- `git status --short`

**Files:**

- Create: `docs/superpowers/plans/2026-06-22-core-application-kernel-progress.md`

- [ ] **Step 1: 运行全量测试**

Run:

```powershell
python -m pytest -q
```

Expected: 全量通过。

- [ ] **Step 2: 生成进度文档**

创建 `docs/superpowers/plans/2026-06-22-core-application-kernel-progress.md`，写入：

```markdown
# Core Application Kernel Progress

## Completed

- Architecture boundary tests:
- Domain models:
- Ports:
- Application state:
- Application kernel:
- Services:
- Adapters:
- UI extraction:

## Current Compatibility Layer

- `app.py` methods still present:
- New modules used by `app.py`:
- New modules not yet wired into `app.py`:

## Remaining High-Risk Areas

- Board sync:
- Recommendation threading:
- UI state:

## Recommended Next Tasks

- Continue with Task 08 if UI formatting helpers are still in `app.py`.
- Continue with Task 14 if poison guard tests exist but implementation is still in `app.py`.
- Continue with Task 18 if board sync predicates are extracted but thinking sync still writes decisions directly in `app.py`.
```

填写每个条目为当前事实，不留空项。若某类未完成，写“未开始”或“部分完成：具体模块名”。

- [ ] **Step 3: 检查依赖边界**

Run:

```powershell
python -m pytest tests/test_architecture_boundaries.py -q
```

Expected: 通过。

- [ ] **Step 4: 交接**

Commit message:

```text
docs: record core kernel migration progress
```

---

## 2. 推荐派发顺序

第一批，适合快速派给 fresh subagent：

1. Task 01
2. Task 02
3. Task 03
4. Task 04
5. Task 05
6. Task 06
7. Task 07
8. Task 10
9. Task 11
10. Task 12

第二批，开始碰 `app.py`，必须串行：

1. Task 08
2. Task 09
3. Task 13
4. Task 14
5. Task 15

第三批，最高风险同步区，必须串行：

1. Task 16
2. Task 17
3. Task 18

第四批，内核镜像和 UI 接入，必须串行：

1. Task 19
2. Task 20
3. Task 21
4. Task 22
5. Task 23
6. Task 24
7. Task 25

## 3. 每个 subagent 的交接摘要模板

每个 subagent 完成任务后，用以下格式回复：

```markdown
## Task NN Summary

Changed files:
- 

Behavior:
- 

Tests:
- `command` -> result
- `python -m pytest -q` -> result

Compatibility:
- Old app.py methods kept:
- New modules introduced:

Risks:
- 

Next recommended task:
- 
```

不要把未验证的状态写成通过。测试未运行时必须写明未运行原因。

## 4. 计划自检

规格覆盖：

- domain 模型：Task 02、03。
- ports：Task 04。
- application kernel：Task 05、06、19、20、21。
- services：Task 07、10、14、15、16、17、18。
- adapters：Task 09、11、12。
- UI 最后接入：Task 22、23。
- 测试迁移：Task 24。
- 进度防腐：Task 25。

范围控制：

- 本计划不要求一次性删除 `app.py` 业务逻辑。
- 本计划不改变算法行为。
- 高风险同步任务被单独拆分，并要求串行执行。
- 所有修改 `app.py` 的任务都保留兼容层。
