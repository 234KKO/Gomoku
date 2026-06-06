# Threat Guard Regression Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prevent the local tactical guard from replacing an engine move with a fallback move that is tactically worse.

**Architecture:** Add a regression test from the lost game position, then tighten fallback selection so any replacement move must pass the same forcing-threat safety check. Keep immediate win and forced-defense priorities unchanged.

**Tech Stack:** Python, NumPy, pytest.

---

### Task 1: Lost Game Regression

**Files:**
- Modify: `tests/test_game_logic.py`

- [ ] **Step 1: Write the failing test**

Add a test that reconstructs the 2026-06-05 lost game after black plays `(9, 7)`. The engine move is `(5, 3)`. The current bug returns `(8, 8)`, which allows a forcing threat chain; the test asserts that the recommendation does not choose `(8, 8)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_game_logic.py::test_tactical_recommendation_does_not_replace_engine_move_with_forcing_loss_from_lost_game -q`

Expected: FAIL because the current recommendation is `(8, 8)`.

### Task 2: Safe Fallback Selection

**Files:**
- Modify: `wuziqi_detector/game_logic.py`
- Test: `tests/test_game_logic.py`

- [ ] **Step 1: Implement minimal fix**

Change risk-reduction fallback selection so a candidate that allows `_move_allows_forcing_threat(...)` is rejected before it can replace the engine move. If no safe replacement exists, keep the engine move.

- [ ] **Step 2: Run focused test**

Run: `python -m pytest tests/test_game_logic.py::test_tactical_recommendation_does_not_replace_engine_move_with_forcing_loss_from_lost_game -q`

Expected: PASS.

- [ ] **Step 3: Run game logic tests**

Run: `python -m pytest tests/test_game_logic.py -q`

Expected: all tests pass.

- [ ] **Step 4: Run full test suite**

Run: `python -m pytest -q`

Expected: all tests pass.
