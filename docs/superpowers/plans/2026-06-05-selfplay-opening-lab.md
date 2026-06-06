# Selfplay Opening Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline opening experimenter that starts from opening prefixes, lets a Gomocup/Rapfi engine play short continuations, and writes auditable JSONL/Markdown results.

**Architecture:** Put testable selfplay logic in `wuziqi_detector/selfplay.py` and keep root `selfplay.py` as a thin CLI wrapper. The runner consumes JSONL jobs or generated book-entry jobs, reuses the existing persistent engine interface, stops on `+M/-M`, invalid/no moves, or a ply cap, and never writes directly into `main_book.jsonl`, `counter_book.jsonl`, or `anti_book.jsonl`.

**Tech Stack:** Python 3, NumPy, existing Gomocup/Rapfi engine wrapper, JSONL, pytest.

---

### Task 1: Job and Result Model

**Files:**
- Create: `wuziqi_detector/selfplay.py`
- Test: `tests/test_selfplay.py`

- [x] **Step 1: Write failing tests for JSONL job loading and result writing**

Run: `python -m pytest tests/test_selfplay.py::test_load_selfplay_jobs_reads_jsonl_prefixes -q`

Expected: FAIL because `wuziqi_detector.selfplay` does not exist.

- [x] **Step 2: Implement dataclasses and JSONL helpers**

Create `SelfPlayJob`, `SelfPlayStep`, `SelfPlayResult`, `load_selfplay_jobs`, and `write_selfplay_results`.

- [x] **Step 3: Run tests**

Run: `python -m pytest tests/test_selfplay.py -q`

Expected: PASS for job/result helper tests.

### Task 2: Short Selfplay Runner

**Files:**
- Modify: `wuziqi_detector/selfplay.py`
- Test: `tests/test_selfplay.py`

- [x] **Step 1: Write failing tests using a fake engine**

Run: `python -m pytest tests/test_selfplay.py::test_run_selfplay_job_alternates_colors_until_ply_cap -q`

Expected: FAIL because `run_selfplay_job` is missing.

- [x] **Step 2: Implement `run_selfplay_job`**

Build the board from the prefix, alternate colors by ply, call `engine.analyze`, append valid moves, record evals/PVs, and stop on ply cap, no move, invalid move, or forced mate/loss text.

- [x] **Step 3: Run tests**

Run: `python -m pytest tests/test_selfplay.py -q`

Expected: PASS.

### Task 3: Seed Jobs from Existing Book

**Files:**
- Modify: `wuziqi_detector/selfplay.py`
- Test: `tests/test_selfplay.py`

- [x] **Step 1: Write failing test for book-entry job generation**

Run: `python -m pytest tests/test_selfplay.py::test_jobs_from_book_entries_start_after_verified_reply -q`

Expected: FAIL because the helper is missing.

- [x] **Step 2: Implement `jobs_from_book_entries`**

For verified book entries, create jobs whose prefix is `sequence + next`, so the experiment tests the continuation after our stored reply.

- [x] **Step 3: Run tests**

Run: `python -m pytest tests/test_selfplay.py -q`

Expected: PASS.

### Task 4: CLI Wrapper

**Files:**
- Create: `selfplay.py`
- Test: `tests/test_selfplay.py`

- [x] **Step 1: Write failing CLI parser smoke test**

Run: `python -m pytest tests/test_selfplay.py::test_build_arg_parser_accepts_jobs_and_output_paths -q`

Expected: FAIL because root `selfplay.py` does not exist.

- [x] **Step 2: Implement CLI wrapper**

Support `--jobs`, `--from-book`, `--source`, `--engine`, `--output`, `--report`, `--max-plies`, `--timeout-ms`, `--threads`, `--hash-mb`, and `--candidate-range`.

- [x] **Step 3: Run tests**

Run: `python -m pytest tests/test_selfplay.py -q`

Expected: PASS.

### Task 5: Verification

**Files:**
- Test: selfplay and related modules

- [x] **Step 1: Run selfplay tests**

Run: `python -m pytest tests/test_selfplay.py -q`

Expected: PASS.

- [x] **Step 2: Run focused integration-adjacent tests**

Run: `python -m pytest tests/test_selfplay.py tests/test_opening_book.py tests/test_counterbook.py tests/test_engine.py -q`

Expected: PASS.

- [x] **Step 3: Run full suite**

Run: `python -m pytest -q`

Expected: PASS or report exact failures.
