# Thinking Budget And Undo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a 30 second total recommendation budget and make recommendations recover cleanly when the opponent undoes moves.

**Architecture:** Keep board-change interpretation in `wuziqi_detector/game_logic.py`, engine timeout configuration in `wuziqi_detector/engine.py`, and UI state/logging in `app.py`. Current play uses freestyle rules; rule-specific forbidden-move logic is reserved for a later change.

**Tech Stack:** Python, Tkinter, NumPy, pytest, Rapfi Gomocup protocol.

---

### Task 1: Board Change Classification

**Files:**
- Modify: `wuziqi_detector/game_logic.py`
- Test: `tests/test_game_logic.py`

- [ ] Add tests for normal opponent move, own move confirmation, undo detection, many-change detection, and no-change detection.
- [ ] Implement `BoardChange` and `classify_board_change(previous, current, own_color, recommended_move=None)`.
- [ ] Run `python -m pytest tests\test_game_logic.py -q`.

### Task 2: Engine Budget

**Files:**
- Modify: `wuziqi_detector/engine.py`
- Test: `tests/test_engine.py`

- [ ] Add tests that `GomocupEngine` defaults to `timeout_ms=28000` and uses an outer process timeout of at least 30 seconds.
- [ ] Implement constants for `TOTAL_THINK_BUDGET_MS=30000` and `ENGINE_THINK_TIMEOUT_MS=28000`.
- [ ] Run `python -m pytest tests\test_engine.py -q`.

### Task 3: UI Integration

**Files:**
- Modify: `app.py`

- [ ] Replace single-new-opponent-move branching with `classify_board_change`.
- [ ] Recompute recommendation on initial board, normal opponent move, undo, and large board changes.
- [ ] Clear stale recommendation after own move confirmation and no-change states only when appropriate.
- [ ] Log `board_change kind=...` and preserve `tactical_guard` logging.
- [ ] Run `python -m pytest -q` and `python -m py_compile app.py wuziqi_detector\detector.py wuziqi_detector\screen_capture.py wuziqi_detector\logging_utils.py wuziqi_detector\game_logic.py wuziqi_detector\engine.py wuziqi_detector\__init__.py`.
