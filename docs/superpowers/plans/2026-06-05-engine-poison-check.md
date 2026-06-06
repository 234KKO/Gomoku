# Engine Poison Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second-pass engine check that rejects candidate moves when the opponent can immediately see a forced mate.

**Architecture:** Keep the existing tactical guard as the final local safety layer. After the main engine analysis returns, simulate the engine move and a few candidate moves, ask the same persistent engine to analyze from the opponent side for a short budget, and replace poisoned moves with the first candidate that does not show opponent `+M`.

**Tech Stack:** Python, NumPy, pytest, existing Rapfi Gomocup engine wrapper.

---

### Task 1: Add Regression Test

**Files:**
- Modify: `tests/test_app.py`

- [ ] **Step 1: Write the failing test**

Add a test that builds the latest losing opening position, uses a fake engine whose main recommendation is `(9, 3)`, makes the opponent analysis return `+M35` for that simulated move, and verifies `_compute_recommendation` selects `(9, 5)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_app.py::test_compute_recommendation_rejects_engine_move_when_opponent_sees_forced_mate -q`

Expected: FAIL because `_compute_recommendation` still returns `(9, 3)`.

### Task 2: Implement Poison Check

**Files:**
- Modify: `wuziqi_detector/engine.py`
- Modify: `app.py`

- [ ] **Step 1: Add constants/helpers**

Add a short poison-check budget constant and helper methods in `app.py` that detect whether an `EngineAnalysis` contains opponent `+M`.

- [ ] **Step 2: Select first non-poisoned candidate**

After the main engine analysis, simulate the engine move and a small ordered candidate list, call `engine.analyze` from the opponent perspective, and replace `engine_move` with the first candidate that does not show opponent forced mate.

- [ ] **Step 3: Preserve existing tactical guard**

Pass the filtered engine move into `tactical_recommendation` so existing immediate-win/blocking and local threat checks still decide the final move.

### Task 3: Verify

**Files:**
- Test: `tests/test_app.py`
- Test: `tests/test_engine.py`
- Test: full suite

- [ ] **Step 1: Run target regression**

Run: `python -m pytest tests/test_app.py::test_compute_recommendation_rejects_engine_move_when_opponent_sees_forced_mate -q`

- [ ] **Step 2: Run app and engine tests**

Run: `python -m pytest tests/test_app.py tests/test_engine.py -q`

- [ ] **Step 3: Run full suite**

Run: `python -m pytest -q`
