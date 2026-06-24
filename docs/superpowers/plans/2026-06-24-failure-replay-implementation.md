# Failure Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a lightweight failed-game archive and an independent PySide6 replay viewer that can restore compact move sequences such as `j9g9h7e9g10e10g8`.

**Architecture:** Keep the realtime Tkinter detector stable by adding only lightweight JSONL persistence and a launch button to the main app. Put replay parsing, board reconstruction, and JSONL IO in a tested pure-Python module; put the PySide6 UI in a separate optional module launched as a subprocess.

**Tech Stack:** Python, pytest, existing `opening_book` coordinate helpers, Tkinter main app, PySide6 replay viewer, JSONL persistence.

---

## File Structure

- Create `wuziqi_detector/failure_games.py`: pure data model, sequence-to-history conversion, board reconstruction, JSONL load/append, duplicate prevention, failure record creation.
- Create `tests/test_failure_games.py`: fast unit tests for sequence parsing, board reconstruction, JSONL behavior, duplicate handling, and deterministic record creation.
- Create `wuziqi_detector/ui/failure_replay.py`: standalone PySide6 replay window. Imports PySide6 lazily so core tests do not require a display.
- Create `tests/test_failure_replay_entrypoint.py`: verifies the replay module exposes a CLI entry point and lazy import helper without importing PySide6 at test import time.
- Modify `app.py`: add save/open buttons, lightweight save helpers, auto-save on forced loss, and subprocess launcher.
- Modify `tests/test_app.py`: add focused tests using `WuziqiDetectorApp.__new__` to avoid starting Tk.
- Modify `requirements.txt`: add `PySide6`.

## Task 1: Core Failure Game Model And Store

**Files:**
- Create: `wuziqi_detector/failure_games.py`
- Create: `tests/test_failure_games.py`

- [ ] **Step 1: Write failing tests for core behavior**

Add `tests/test_failure_games.py`:

```python
import json
from datetime import datetime, timezone

import numpy as np

from wuziqi_detector.game_logic import BLACK, EMPTY, WHITE
from wuziqi_detector.failure_games import (
    FailureGameRecord,
    append_failure_record,
    board_at_ply,
    create_failure_record,
    history_from_sequence,
    load_failure_records,
)


def test_history_from_sequence_assigns_colors_by_turn():
    assert history_from_sequence("j9g9h7") == [
        (6, 9, BLACK),
        (6, 6, WHITE),
        (8, 7, BLACK),
    ]


def test_board_at_ply_rebuilds_partial_position():
    history = history_from_sequence("j9g9h7")

    board = board_at_ply(history, 2)

    assert board.shape == (15, 15)
    assert int(board[6, 9]) == BLACK
    assert int(board[6, 6]) == WHITE
    assert int(board[8, 7]) == EMPTY


def test_create_failure_record_uses_compact_sequence_and_metadata():
    clock = lambda: datetime(2026, 6, 24, 20, 31, 2, tzinfo=timezone.utc)

    record = create_failure_record(
        [(6, 9, BLACK), (6, 6, WHITE)],
        reason="forced_loss",
        own_color=WHITE,
        eval_text="-M5",
        source="auto",
        now=clock,
    )

    assert record.sequence == "j9g9"
    assert record.id == "20260624-203102-0002"
    assert record.move_count == 2
    assert record.reason == "forced_loss"
    assert record.own_color == WHITE
    assert record.eval == "-M5"
    assert record.source == "auto"


def test_append_and_load_failure_records_jsonl(tmp_path):
    path = tmp_path / "failure_games.jsonl"
    record = FailureGameRecord(
        id="r1",
        sequence="j9g9",
        reason="manual",
        own_color=WHITE,
        move_count=2,
        eval="",
        created_at="2026-06-24T20:31:02+00:00",
        source="manual",
    )

    appended = append_failure_record(path, record)
    records = load_failure_records(path)

    assert appended is True
    assert records == [record]


def test_append_failure_record_skips_duplicate_sequence(tmp_path):
    path = tmp_path / "failure_games.jsonl"
    record = FailureGameRecord(
        id="r1",
        sequence="j9g9",
        reason="manual",
        own_color=WHITE,
        move_count=2,
        eval="",
        created_at="2026-06-24T20:31:02+00:00",
        source="manual",
    )

    assert append_failure_record(path, record) is True
    assert append_failure_record(path, record) is False

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["sequence"] == "j9g9"


def test_load_failure_records_skips_invalid_json_and_invalid_sequence(tmp_path):
    path = tmp_path / "failure_games.jsonl"
    path.write_text(
        "\n".join(
            [
                "{bad json",
                json.dumps(
                    {
                        "id": "bad-sequence",
                        "sequence": "bad",
                        "reason": "manual",
                        "own_color": WHITE,
                        "move_count": 1,
                        "eval": "",
                        "created_at": "2026-06-24T20:31:02+00:00",
                        "source": "manual",
                    }
                ),
                json.dumps(
                    {
                        "id": "ok",
                        "sequence": "j9",
                        "reason": "manual",
                        "own_color": BLACK,
                        "move_count": 1,
                        "eval": "",
                        "created_at": "2026-06-24T20:31:02+00:00",
                        "source": "manual",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    records = load_failure_records(path)

    assert records == [
        FailureGameRecord(
            id="ok",
            sequence="j9",
            reason="manual",
            own_color=BLACK,
            move_count=1,
            eval="",
            created_at="2026-06-24T20:31:02+00:00",
            source="manual",
        )
    ]
```

- [ ] **Step 2: Run tests to verify RED**

Run: `pytest tests/test_failure_games.py -q`

Expected: FAIL because `wuziqi_detector.failure_games` does not exist.

- [ ] **Step 3: Implement core module**

Create `wuziqi_detector/failure_games.py` with:

```python
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from wuziqi_detector.game_logic import BLACK, EMPTY, WHITE, MoveHistory
from wuziqi_detector.opening_book import history_to_sequence, sequence_to_moves

DEFAULT_FAILURE_GAMES_PATH = Path("data/failure_games.jsonl")


@dataclass(frozen=True)
class FailureGameRecord:
    id: str
    sequence: str
    reason: str
    own_color: int
    move_count: int
    eval: str = ""
    created_at: str = ""
    source: str = "manual"


def history_from_sequence(sequence: str) -> MoveHistory:
    return [
        (row, col, BLACK if index % 2 == 0 else WHITE)
        for index, (row, col) in enumerate(sequence_to_moves(sequence))
    ]


def board_at_ply(history: Iterable[tuple[int, int, int]], ply: int, board_size: int = 15) -> np.ndarray:
    board = np.full((board_size, board_size), EMPTY, dtype=np.uint8)
    for row, col, stone in list(history)[: max(0, int(ply))]:
        if 0 <= row < board_size and 0 <= col < board_size:
            board[row, col] = int(stone)
    return board


def create_failure_record(
    history: Iterable[tuple[int, int, int]],
    *,
    reason: str,
    own_color: int,
    eval_text: str = "",
    source: str = "manual",
    now: Callable[[], datetime] | None = None,
) -> FailureGameRecord:
    moves = list(history)
    created_at_dt = (now or datetime.now)()
    created_at = created_at_dt.isoformat()
    sequence = history_to_sequence(moves)
    return FailureGameRecord(
        id=f"{created_at_dt.strftime('%Y%m%d-%H%M%S')}-{len(moves):04d}",
        sequence=sequence,
        reason=str(reason),
        own_color=int(own_color),
        move_count=len(moves),
        eval=str(eval_text or ""),
        created_at=created_at,
        source=str(source),
    )


def append_failure_record(path: str | Path, record: FailureGameRecord) -> bool:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if any(existing.sequence == record.sequence for existing in load_failure_records(destination)):
        return False
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return True


def load_failure_records(path: str | Path) -> list[FailureGameRecord]:
    source = Path(path)
    if not source.exists():
        return []
    records: list[FailureGameRecord] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            record = FailureGameRecord(
                id=str(payload["id"]),
                sequence=str(payload["sequence"]).strip().lower(),
                reason=str(payload.get("reason", "manual")),
                own_color=int(payload.get("own_color", WHITE)),
                move_count=int(payload.get("move_count", 0)),
                eval=str(payload.get("eval", "")),
                created_at=str(payload.get("created_at", "")),
                source=str(payload.get("source", "manual")),
            )
            sequence_to_moves(record.sequence)
        except Exception:
            continue
        records.append(record)
    return records
```

- [ ] **Step 4: Run tests to verify GREEN**

Run: `pytest tests/test_failure_games.py -q`

Expected: PASS.

- [ ] **Step 5: Commit task**

Run:

```bash
git add wuziqi_detector/failure_games.py tests/test_failure_games.py
git commit -m "Add failure game archive model"
```

## Task 2: PySide6 Replay Viewer

**Files:**
- Create: `wuziqi_detector/ui/failure_replay.py`
- Create: `tests/test_failure_replay_entrypoint.py`
- Modify: `requirements.txt`

- [ ] **Step 1: Write failing entrypoint tests**

Add `tests/test_failure_replay_entrypoint.py`:

```python
import importlib


def test_failure_replay_module_imports_without_pyside6_side_effects():
    module = importlib.import_module("wuziqi_detector.ui.failure_replay")

    assert callable(module.main)
    assert callable(module.run_replay_viewer)


def test_failure_replay_default_title_is_human_readable():
    module = importlib.import_module("wuziqi_detector.ui.failure_replay")

    assert module.WINDOW_TITLE == "失败棋谱库 / 复盘"
```

- [ ] **Step 2: Run tests to verify RED**

Run: `pytest tests/test_failure_replay_entrypoint.py -q`

Expected: FAIL because `wuziqi_detector.ui.failure_replay` does not exist.

- [ ] **Step 3: Implement replay viewer**

Create `wuziqi_detector/ui/failure_replay.py`. The module must:

- define `WINDOW_TITLE = "失败棋谱库 / 复盘"`;
- expose `main(argv=None) -> int`;
- expose `run_replay_viewer(path=DEFAULT_FAILURE_GAMES_PATH) -> int`;
- import PySide6 only inside `_load_qt()` or functions called after launch;
- render a left record list, a right board widget, and replay controls;
- use `load_failure_records()`, `history_from_sequence()`, and `board_at_ply()`;
- default to showing the selected record at final ply.

The implementation should create these classes:

- `BoardReplayWidget(QWidget)`: paints the board and current stones.
- `FailureReplayWindow(QMainWindow)`: owns records, selected history, current ply, list, details, and controls.

- [ ] **Step 4: Add dependency**

Add this line to `requirements.txt`:

```text
PySide6
```

- [ ] **Step 5: Run tests to verify GREEN**

Run: `pytest tests/test_failure_replay_entrypoint.py tests/test_failure_games.py -q`

Expected: PASS.

- [ ] **Step 6: Commit task**

Run:

```bash
git add wuziqi_detector/ui/failure_replay.py tests/test_failure_replay_entrypoint.py requirements.txt
git commit -m "Add PySide6 failure replay viewer"
```

## Task 3: Main App Failure Recording Integration

**Files:**
- Modify: `app.py`
- Modify: `tests/test_app.py`

- [ ] **Step 1: Write failing app integration tests**

Append tests to `tests/test_app.py`:

```python
def test_save_failure_game_writes_current_history(tmp_path):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.move_history = _history_from_sequence("j9g9")
    app.failure_games_path = tmp_path / "failure_games.jsonl"
    app.own_color_var = type("ColorVar", (), {"get": lambda self: "white"})()
    app.status_var = type("Status", (), {"set": lambda self, message: setattr(self, "message", message)})()
    app.engine_analysis = EngineAnalysis(move=None, lines=[], candidates=[])
    app.last_saved_failure_sequence = None

    saved = app._save_current_failure_game(reason="manual", source="manual")

    assert saved is True
    assert "已保存失败棋谱" in app.status_var.message


def test_save_failure_game_skips_duplicate_sequence(tmp_path):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.move_history = _history_from_sequence("j9g9")
    app.failure_games_path = tmp_path / "failure_games.jsonl"
    app.own_color_var = type("ColorVar", (), {"get": lambda self: "white"})()
    app.status_var = type("Status", (), {"set": lambda self, message: setattr(self, "message", message)})()
    app.engine_analysis = EngineAnalysis(move=None, lines=[], candidates=[])
    app.last_saved_failure_sequence = None

    assert app._save_current_failure_game(reason="manual", source="manual") is True
    assert app._save_current_failure_game(reason="manual", source="manual") is False


def test_accept_finished_recommendation_auto_saves_forced_loss(tmp_path):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.failure_games_path = tmp_path / "failure_games.jsonl"
    app.move_history = _history_from_sequence("j9g9")
    app.own_color_var = type("ColorVar", (), {"get": lambda self: "white"})()
    app.status_var = type("Status", (), {"set": lambda self, message: setattr(self, "message", message)})()
    app.last_saved_failure_sequence = None
    app._ensure_application_kernel = lambda: type("Kernel", (), {"handle": lambda self, command: None})()
    app._maybe_auto_play_recommendation = lambda result: None
    app.refresh_preview = lambda: None
    app.image_bgr = None
    app.last_detection_result = None
    app.no_move_recommendation_board_signature = None

    result = {
        "request_id": 1,
        "move": None,
        "source": "engine",
        "status": "forced_loss",
        "urgent_moves": [],
        "engine_move": None,
        "candidates": [],
        "analysis": EngineAnalysis(
            move=None,
            lines=[EngineLine(depth="1", eval_text="-M5", pv=[])],
            candidates=[],
        ),
        "error": None,
        "elapsed_ms": 100,
    }

    app._accept_finished_recommendation(result)

    assert app.failure_games_path.exists()
```

- [ ] **Step 2: Run tests to verify RED**

Run: `pytest tests/test_app.py::test_save_failure_game_writes_current_history tests/test_app.py::test_save_failure_game_skips_duplicate_sequence tests/test_app.py::test_accept_finished_recommendation_auto_saves_forced_loss -q`

Expected: FAIL because app methods and attributes are missing.

- [ ] **Step 3: Implement app helpers and buttons**

Modify `app.py`:

- import `subprocess` and `sys`;
- import `DEFAULT_FAILURE_GAMES_PATH`, `append_failure_record`, `create_failure_record`;
- import `history_to_sequence`;
- set `self.failure_games_path = DEFAULT_FAILURE_GAMES_PATH` and `self.last_saved_failure_sequence = None` in `__init__`;
- add a sidebar label frame named `失败复盘` with buttons:
  - `保存当前失败局` -> `_on_save_failure_game_clicked`;
  - `失败棋谱库` -> `_open_failure_replay_viewer`;
- add `_own_color_value() -> int`;
- add `_latest_loss_eval_text() -> str`;
- add `_save_current_failure_game(reason, source) -> bool`;
- add `_on_save_failure_game_clicked()`;
- add `_open_failure_replay_viewer()`.

The subprocess launcher should run:

```python
[sys.executable, "-m", "wuziqi_detector.ui.failure_replay", str(self.failure_games_path)]
```

The auto-save hook in `_accept_finished_recommendation()` should call:

```python
if _analysis_shows_forced_loss(self.engine_analysis):
    self._save_current_failure_game(reason="forced_loss", source="auto")
```

- [ ] **Step 4: Run app integration tests to verify GREEN**

Run: `pytest tests/test_app.py::test_save_failure_game_writes_current_history tests/test_app.py::test_save_failure_game_skips_duplicate_sequence tests/test_app.py::test_accept_finished_recommendation_auto_saves_forced_loss -q`

Expected: PASS.

- [ ] **Step 5: Commit task**

Run:

```bash
git add app.py tests/test_app.py
git commit -m "Integrate failure game recording"
```

## Task 4: Focused Verification

**Files:**
- Verify all modified files.

- [ ] **Step 1: Run focused test suite**

Run:

```bash
pytest tests/test_failure_games.py tests/test_failure_replay_entrypoint.py tests/test_app.py::test_save_failure_game_writes_current_history tests/test_app.py::test_save_failure_game_skips_duplicate_sequence tests/test_app.py::test_accept_finished_recommendation_auto_saves_forced_loss -q
```

Expected: PASS.

- [ ] **Step 2: Run existing coordinate/book tests**

Run:

```bash
pytest tests/test_opening_book.py tests/test_counterbook.py -q
```

Expected: PASS.

- [ ] **Step 3: Run a syntax import check for the replay module**

Run:

```bash
python -m wuziqi_detector.ui.failure_replay --help
```

Expected: exit code 0 and usage text.

- [ ] **Step 4: Commit any final fixes**

If verification required fixes, commit them with:

```bash
git add <changed files>
git commit -m "Stabilize failure replay feature"
```
