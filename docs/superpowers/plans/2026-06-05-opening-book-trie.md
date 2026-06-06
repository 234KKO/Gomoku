# Opening Book Trie Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hardcoded opening-book dictionary with a JSONL-backed Trie book that supports symmetry normalization and Anti-Book filtering.

**Architecture:** Add a focused `wuziqi_detector/opening_book.py` module for coordinate parsing, JSONL loading, symmetry canonicalization, Trie lookup, and Anti-Book checks. Keep `app.py` as the UI/orchestration layer and make its `_opening_book_move` delegate to the new book module while preserving the existing hardcoded replies through `data/books/main_book.jsonl`.

**Tech Stack:** Python 3, NumPy, JSONL files, pytest.

---

### Task 1: Opening Book Core

**Files:**
- Create: `wuziqi_detector/opening_book.py`
- Test: `tests/test_opening_book.py`

- [x] **Step 1: Write failing tests for move serialization, JSONL loading, and direct lookup**

Run: `python -m pytest tests/test_opening_book.py -q`

Expected: FAIL because `wuziqi_detector.opening_book` does not exist.

- [x] **Step 2: Implement JSONL-backed book lookup**

Create `OpeningBook`, `BookEntry`, `move_to_code`, `code_to_move`, `history_to_sequence`, and `load_book_entries`.

- [x] **Step 3: Run tests**

Run: `python -m pytest tests/test_opening_book.py -q`

Expected: PASS.

### Task 2: Symmetry Normalization

**Files:**
- Modify: `wuziqi_detector/opening_book.py`
- Test: `tests/test_opening_book.py`

- [x] **Step 1: Write failing tests for mirrored/rotated lookup**

Run: `python -m pytest tests/test_opening_book.py::test_opening_book_matches_symmetric_position_and_returns_real_board_move -q`

Expected: FAIL because lookup only matches exact positions.

- [x] **Step 2: Implement eight board transforms and inverse reply mapping**

Add transform helpers, canonical sequence selection, and store entries under canonical keys.

- [x] **Step 3: Run tests**

Run: `python -m pytest tests/test_opening_book.py -q`

Expected: PASS.

### Task 3: Anti-Book Filtering

**Files:**
- Modify: `wuziqi_detector/opening_book.py`
- Test: `tests/test_opening_book.py`

- [x] **Step 1: Write failing tests for blocking poisoned moves**

Run: `python -m pytest tests/test_opening_book.py::test_anti_book_blocks_bad_move_and_falls_back_to_safe_candidate -q`

Expected: FAIL because anti-book entries are not loaded.

- [x] **Step 2: Implement anti-book loading and filtering**

Add `AntiBookEntry` support and choose the highest-weight verified candidate not marked bad for the same prefix.

- [x] **Step 3: Run tests**

Run: `python -m pytest tests/test_opening_book.py -q`

Expected: PASS.

### Task 4: Data Files and App Integration

**Files:**
- Create: `data/books/main_book.jsonl`
- Create: `data/books/anti_book.jsonl`
- Modify: `app.py`
- Modify: `tests/test_app.py`

- [x] **Step 1: Write failing app tests for file-backed old branch compatibility**

Run: `python -m pytest tests/test_app.py::test_compute_recommendation_uses_opening_replies_for_early_rapfi_branches -q`

Expected: PASS after integration and data migration; old behavior must be preserved.

- [x] **Step 2: Migrate current hardcoded replies to `data/books/main_book.jsonl`**

Each JSONL row uses `sequence`, `next`, `color`, `weight`, `source`, and `verified`.

- [x] **Step 3: Replace `_opening_book_move` lookup**

Load the default book once and query it instead of `OPENING_BOOK_REPLIES`.

- [x] **Step 4: Run focused app tests**

Run: `python -m pytest tests/test_app.py::test_compute_recommendation_uses_opening_reply_for_known_rapfi_branch tests/test_app.py::test_compute_recommendation_uses_opening_replies_for_early_rapfi_branches -q`

Expected: PASS.

### Task 5: Verification

**Files:**
- Test: all modified areas

- [x] **Step 1: Run book tests**

Run: `python -m pytest tests/test_opening_book.py -q`

Expected: PASS.

- [x] **Step 2: Run app tests**

Run: `python -m pytest tests/test_app.py -q`

Expected: PASS or report unrelated pre-existing failures with exact output.

- [x] **Step 3: Run full suite**

Run: `python -m pytest -q`

Expected: PASS or report unrelated pre-existing failures with exact output.
