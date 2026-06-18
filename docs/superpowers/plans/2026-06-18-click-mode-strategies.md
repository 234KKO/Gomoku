# Click Mode Strategies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the auto-play click-mode radio buttons with an extensible dropdown and add a hover-then-click mode for platforms that require a pre-move red frame.

**Architecture:** Keep click-mode choice as a stable string key in `click_mode_var`. The settings dialog uses a separate display variable for human-readable labels, while `WuziqiDetectorApp._click_screen_point` passes mode flags to the module-level `click_screen_point` executor. The executor owns the Windows mouse event sequence.

**Tech Stack:** Python, Tkinter `ttk`, pytest, Windows `ctypes.windll.user32` API abstraction already used by `app.py`.

---

### Task 1: Settings Dropdown

**Files:**
- Modify: `tests/test_app.py`
- Modify: `app.py`

- [x] **Step 1: Write the failing test**

Change `test_settings_dialog_exposes_click_mode_switch` to capture `ttk.Combobox` construction for `app.click_mode_display_var`, and assert its `values` are `("单击落子", "双击落子", "先移到落点，红框后单击", "先移到落点，红框后双击")`.

- [x] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_app.py::test_settings_dialog_exposes_click_mode_switch -q`

Expected: FAIL because the current dialog still creates radio buttons and no click-mode combobox.

- [x] **Step 3: Write minimal implementation**

Replace the two click-mode radiobuttons in `_open_settings_dialog` with a readonly combobox bound to `self.click_mode_var`.

- [x] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_app.py::test_settings_dialog_exposes_click_mode_switch -q`

Expected: PASS.

### Task 2: Hover-Then-Click Strategy

**Files:**
- Modify: `tests/test_app.py`
- Modify: `app.py`

- [x] **Step 1: Write the failing tests**

Update `test_click_screen_point_uses_selected_click_mode` so `hover_then_click` is passed to the module-level click function. Add a module-level test that patches `os.name`, `ctypes.windll.user32`, and `time.sleep`, then asserts `click_screen_point((100, 200), hover_then_click=True)` moves, sleeps, clicks once, and returns `True`.

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_app.py::test_click_screen_point_uses_selected_click_mode tests/test_app.py::test_click_screen_point_hover_then_click_waits_before_single_click -q`

Expected: FAIL because the function has no `hover_then_click` argument yet.

- [x] **Step 3: Write minimal implementation**

Extend `click_screen_point(point, double_click=False, hover_then_click=False)` so it activates the window under the target point for `hover_then_click`, calls `time.sleep(0.45)` after `SetCursorPos`, then sends left down/up through Windows `SendInput` with a `0.06` second hold. Keep `mouse_event` as the fallback when `SendInput` is unavailable. Extend `_click_screen_point` to pass `hover_then_click=self.click_mode_var.get() == "hover_then_click"`.

- [x] **Step 4: Run related tests**

Run: `python -m pytest tests/test_app.py::test_settings_dialog_exposes_click_mode_switch tests/test_app.py::test_click_screen_point_uses_selected_click_mode tests/test_app.py::test_click_screen_point_hover_then_click_waits_before_single_click -q`

Expected: PASS.

### Task 3: Regression Sweep

**Files:**
- Test: `tests/test_app.py`

- [x] **Step 1: Run app tests around auto-play**

Run: `python -m pytest tests/test_app.py -q`

Expected: PASS for app-level tests, or only unrelated pre-existing failures from the dirty working tree.

- [x] **Step 2: Review git diff**

Run: `git diff -- app.py tests/test_app.py docs/superpowers/specs/2026-06-18-click-mode-strategies-design.md docs/superpowers/plans/2026-06-18-click-mode-strategies.md`

Expected: Diff is limited to click-mode UI, click-mode execution, tests, and the two docs.
