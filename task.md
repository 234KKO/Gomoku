# Batch16-Batch23 White Surprise Sweep Task Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or an equivalent fresh-worker flow. Each batch is one task. The controller must use a fresh subagent with no inherited conversation context for every batch when the platform supports it.

**Goal:** Finish the remaining balanced / black_advantage white-surprise sweep from batch16 through batch23, writing verified poisoned replies into Anti-Book and marking each task complete only after tests and process checks pass.

**Architecture:** Each task scans exactly 6 opening prefixes, confirms any pending white replies by selfplay, triages the results, updates regression tests before Anti-Book entries, then verifies locally. Tasks are sequential because each batch creates new Anti-Book knowledge that the next batch should respect, and the controller must throttle subagent creation to reduce 429 retry failures.

**Tech Stack:** Python, pytest, Rapfi (`Rapfi-engine/pbrain-rapfi-windows-avx2.exe`), JSONL data files, PowerShell.

---

## Controller Rules

- Always respond in Simplified Chinese when reporting progress.
- Do not ask the user whether to continue between tasks.
- Do not revert unrelated changes.
- Do not commit unless the user explicitly asks.
- Use exactly one fresh subagent per task if available:
  - Never run multiple batch workers in parallel.
  - Spawn worker with `fork_context:false`.
  - Give the worker only this `task.md`, the target task block, and the shared execution protocol.
  - After the worker finishes, verify the changed files and tests in the controller context.
  - Close that worker before starting any next worker.
  - Wait at least 60 seconds after closing the worker before spawning the next unchecked task:

```powershell
Start-Sleep -Seconds 60
```

  - If a worker fails with `429 Too Many Requests`, close it, wait at least 180 seconds, then retry the same batch once inline or with a new fresh worker. Do not launch another subagent during the cooldown.
- If subagents are unavailable, execute tasks inline, but keep each batch as a strict checkpoint and reload `task.md` before the next task.
- A task checkbox may be marked complete only after:
  - scan outputs exist,
  - confirm / reconfirm triage has no remaining bad or survivor follow-up jobs,
  - if the only remaining follow-up after final confirm is a `Promising` white forced mate / black forced loss job, record it as a promising candidate and do not block task completion,
  - regression test has gone red before Anti-Book update and green after,
  - focused tests pass,
  - full pytest passes,
  - no matching batch process remains.

## Shared Execution Protocol For Each Batch

Replace `N` with the task batch number.

1. Create `data/books/opening_26_target_batchN.jsonl` with the exact 6 JSONL rows from the task.
2. Run scan:

```powershell
python white_surprise_book.py --candidates data/books/opening_26_target_batchN.jsonl --output data/books/white_surprise_book_batchN_pending.jsonl --audit-output data/books/white_surprise_book_batchN_audit.jsonl --confirm-jobs-output data/selfplay/jobs_white_surprise_batchN_confirm.jsonl --max-candidates 12 --low-popularity-max 1 --white-timeout-ms 3000 --black-timeout-ms 7000 --risk-timeout-ms 7000 --max-eval-gap 500 --min-final-score -500 --confirm-max-plies 36 --confirm-timeout-ms 3000 --threads 8 --hash-mb 128 *> data/reports/white_surprise_batchN_scan.run.out
```

If PowerShell redirection must separate stderr, use:

```powershell
python white_surprise_book.py --candidates data/books/opening_26_target_batchN.jsonl --output data/books/white_surprise_book_batchN_pending.jsonl --audit-output data/books/white_surprise_book_batchN_audit.jsonl --confirm-jobs-output data/selfplay/jobs_white_surprise_batchN_confirm.jsonl --max-candidates 12 --low-popularity-max 1 --white-timeout-ms 3000 --black-timeout-ms 7000 --risk-timeout-ms 7000 --max-eval-gap 500 --min-final-score -500 --confirm-max-plies 36 --confirm-timeout-ms 3000 --threads 8 --hash-mb 128 > data/reports/white_surprise_batchN_scan.run.out 2> data/reports/white_surprise_batchN_scan.run.err
```

3. Run confirm if `data/selfplay/jobs_white_surprise_batchN_confirm.jsonl` is non-empty:

```powershell
python selfplay.py --jobs data/selfplay/jobs_white_surprise_batchN_confirm.jsonl --output data/selfplay/white_surprise_batchN_confirm.jsonl --report data/reports/white_surprise_batchN_confirm.md > data/reports/white_surprise_batchN_confirm.run.out 2> data/reports/white_surprise_batchN_confirm.run.err
```

4. Run confirm triage:

```powershell
python triage_selfplay.py --input data/selfplay/white_surprise_batchN_confirm.jsonl --report data/reports/white_surprise_batchN_confirm_triage.md --title "White Surprise BatchN Confirm" --jobs-out data/selfplay/jobs_white_surprise_batchN_reconfirm.jsonl --source-name white_surprise_batchN_confirm --confirm-max-plies 48 --confirm-timeout-ms 5000 --survivor-limit 1
```

5. If `jobs_white_surprise_batchN_reconfirm.jsonl` is non-empty, run reconfirm:

```powershell
python selfplay.py --jobs data/selfplay/jobs_white_surprise_batchN_reconfirm.jsonl --output data/selfplay/white_surprise_batchN_reconfirm.jsonl --report data/reports/white_surprise_batchN_reconfirm.md > data/reports/white_surprise_batchN_reconfirm.run.out 2> data/reports/white_surprise_batchN_reconfirm.run.err
python triage_selfplay.py --input data/selfplay/white_surprise_batchN_reconfirm.jsonl --report data/reports/white_surprise_batchN_reconfirm_triage.md --title "White Surprise BatchN Reconfirm" --jobs-out data/selfplay/jobs_white_surprise_batchN_final_confirm.jsonl --source-name white_surprise_batchN_reconfirm --confirm-max-plies 60 --confirm-timeout-ms 7000 --survivor-limit 1
```

6. If `jobs_white_surprise_batchN_final_confirm.jsonl` is non-empty, run final confirm:

```powershell
python selfplay.py --jobs data/selfplay/jobs_white_surprise_batchN_final_confirm.jsonl --output data/selfplay/white_surprise_batchN_final_confirm.jsonl --report data/reports/white_surprise_batchN_final_confirm.md > data/reports/white_surprise_batchN_final_confirm.run.out 2> data/reports/white_surprise_batchN_final_confirm.run.err
python triage_selfplay.py --input data/selfplay/white_surprise_batchN_final_confirm.jsonl --report data/reports/white_surprise_batchN_final_confirm_triage.md --title "White Surprise BatchN Final Confirm" --jobs-out data/selfplay/jobs_white_surprise_batchN_done_followup.jsonl --source-name white_surprise_batchN_final_confirm --confirm-max-plies 72 --confirm-timeout-ms 9000 --survivor-limit 1
```

If `jobs_white_surprise_batchN_done_followup.jsonl` is non-empty only because final triage still reports `Promising` white forced mate / black forced loss rows, stop there and record the promising candidate. Do not add those rows to Anti-Book.

7. Generate test tuples and Anti-Book rows from every `Avoid For Now` table:

```powershell
@'
import json
import re
import sys
from pathlib import Path

batch = sys.argv[1]
move_re = re.compile(r"[a-o](?:1[0-5]|[1-9])")
stages = [
    ("confirm", Path(f"data/reports/white_surprise_batch{batch}_confirm_triage.md")),
    ("reconfirm", Path(f"data/reports/white_surprise_batch{batch}_reconfirm_triage.md")),
    ("final_confirm", Path(f"data/reports/white_surprise_batch{batch}_final_confirm_triage.md")),
]

test_tuples = []
anti_rows = []
for stage, path in stages:
    if not path.exists():
        continue
    source = f"white_surprise_batch{batch}_{stage}"
    in_avoid = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "## Avoid For Now":
            in_avoid = True
            continue
        if in_avoid and line.startswith("## "):
            break
        match = re.search(r"\| `([^`]+)` \| ([^|]+) \|", line)
        if not match:
            continue
        full_sequence = match.group(1)
        signal = match.group(2)
        if full_sequence == "Prefix":
            continue
        moves = move_re.findall(full_sequence)
        if len(moves) < 2:
            continue
        eval_match = re.search(r"`([^`]+)`", signal)
        eval_text = eval_match.group(1) if eval_match else signal.strip()
        if "white-to-move" in signal and eval_text.startswith("-M"):
            reason = "white_surprise_confirm_white_forced_loss"
            black_eval = f"white-to-move {eval_text}"
        else:
            reason = "white_surprise_confirm_black_forced_mate"
            black_eval = eval_text
        prefix = "".join(moves[:-1])
        bad_move = moves[-1]
        test_tuples.append((prefix, bad_move))
        anti_rows.append({
            "prefix": prefix,
            "bad_move": bad_move,
            "reason": reason,
            "black_eval": black_eval,
            "source": source,
            "verification": str(path).replace("\\", "/"),
        })

print("TEST_TUPLES")
for prefix, bad_move in test_tuples:
    print(f'        ("{prefix}", "{bad_move}"),')
print("ANTI_BOOK_ROWS")
for row in anti_rows:
    print(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
'@ | python - N
```

8. TDD update:
   - Add the generated `TEST_TUPLES` lines to `tests/test_opening_book.py::test_real_anti_book_blocks_recent_white_surprise_avoid_moves`.
   - Run:

```powershell
python -m pytest tests/test_opening_book.py::test_real_anti_book_blocks_recent_white_surprise_avoid_moves -q
```

Expected before Anti-Book update: failure on a new unblocked move.

9. Append the generated `ANTI_BOOK_ROWS` lines to `data/books/anti_book.jsonl` only after the regression test fails for the new tuples.

10. Re-run red-green and verification:

```powershell
python -m pytest tests/test_opening_book.py::test_real_anti_book_blocks_recent_white_surprise_avoid_moves -q
python -m pytest tests/test_opening_book.py tests/test_white_surprise_book.py tests/test_selfplay_triage.py -q
python -m pytest -q
```

11. Check residual processes:

```powershell
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'white_surprise_book.py|selfplay.py|triage_selfplay.py|batchN' } | Select-Object ProcessId,Name,CommandLine,CreationDate,ParentProcessId
```

Only the query process itself may appear. Do not touch unrelated `python app.py` or Rapfi children.

12. Mark the task checkbox complete in this file and continue to the next unchecked batch.

---

## Tasks

### Task 16: Batch16 Sweep

**Files:**
- Create: `data/books/opening_26_target_batch16.jsonl`
- Create: `data/books/white_surprise_book_batch16_pending.jsonl`
- Create: `data/books/white_surprise_book_batch16_audit.jsonl`
- Create: `data/selfplay/jobs_white_surprise_batch16_confirm.jsonl`
- Create as needed: `data/selfplay/white_surprise_batch16_confirm.jsonl`, `data/selfplay/white_surprise_batch16_reconfirm.jsonl`, `data/selfplay/white_surprise_batch16_final_confirm.jsonl`
- Create reports under: `data/reports/white_surprise_batch16_*`
- Modify after red test: `tests/test_opening_book.py`, `data/books/anti_book.jsonl`

- [x] **Batch16 complete**

Target rows:

```jsonl
{"opening":"水月","family":"indirect","black3":"j7","white4":"j8","black5":"h10","verdict":"black_advantage","source":"white_surprise_target_batch16","verified":false}
{"opening":"水月","family":"indirect","black3":"j7","white4":"h7","black5":"i8","verdict":"black_advantage","source":"white_surprise_target_batch16","verified":false}
{"opening":"恒星","family":"indirect","black3":"j8","white4":"i8","black5":"i10","verdict":"black_advantage","source":"white_surprise_target_batch16","verified":false}
{"opening":"恒星","family":"indirect","black3":"j8","white4":"h7","black5":"i10","verdict":"black_advantage","source":"white_surprise_target_batch16","verified":false}
{"opening":"恒星","family":"indirect","black3":"j8","white4":"h7","black5":"j9","verdict":"black_advantage","source":"white_surprise_target_batch16","verified":false}
{"opening":"恒星","family":"indirect","black3":"j8","white4":"i7","black5":"h7","verdict":"black_advantage","source":"white_surprise_target_batch16","verified":false}
```

### Task 17: Batch17 Sweep

**Files:**
- Create: `data/books/opening_26_target_batch17.jsonl`
- Create: `data/books/white_surprise_book_batch17_pending.jsonl`
- Create: `data/books/white_surprise_book_batch17_audit.jsonl`
- Create: `data/selfplay/jobs_white_surprise_batch17_confirm.jsonl`
- Create as needed: `data/selfplay/white_surprise_batch17_confirm.jsonl`, `data/selfplay/white_surprise_batch17_reconfirm.jsonl`, `data/selfplay/white_surprise_batch17_final_confirm.jsonl`
- Create reports under: `data/reports/white_surprise_batch17_*`
- Modify after red test: `tests/test_opening_book.py`, `data/books/anti_book.jsonl`

- [x] **Batch17 complete**

Target rows:

```jsonl
{"opening":"恒星","family":"indirect","black3":"j8","white4":"i7","black5":"i10","verdict":"black_advantage","source":"white_surprise_target_batch17","verified":false}
{"opening":"流星","family":"indirect","black3":"j6","white4":"i7","black5":"i8","verdict":"balanced","source":"white_surprise_target_batch17","verified":false}
{"opening":"流星","family":"indirect","black3":"j6","white4":"i7","black5":"k7","verdict":"balanced","source":"white_surprise_target_batch17","verified":false}
{"opening":"流星","family":"indirect","black3":"j6","white4":"g8","black5":"j7","verdict":"black_advantage","source":"white_surprise_target_batch17","verified":false}
{"opening":"流星","family":"indirect","black3":"j6","white4":"g8","black5":"h9","verdict":"balanced","source":"white_surprise_target_batch17","verified":false}
{"opening":"流星","family":"indirect","black3":"j6","white4":"g8","black5":"j8","verdict":"balanced","source":"white_surprise_target_batch17","verified":false}
```

### Task 18: Batch18 Sweep

**Files:**
- Create: `data/books/opening_26_target_batch18.jsonl`
- Create: `data/books/white_surprise_book_batch18_pending.jsonl`
- Create: `data/books/white_surprise_book_batch18_audit.jsonl`
- Create: `data/selfplay/jobs_white_surprise_batch18_confirm.jsonl`
- Create as needed: `data/selfplay/white_surprise_batch18_confirm.jsonl`, `data/selfplay/white_surprise_batch18_reconfirm.jsonl`, `data/selfplay/white_surprise_batch18_final_confirm.jsonl`
- Create reports under: `data/reports/white_surprise_batch18_*`
- Modify after red test: `tests/test_opening_book.py`, `data/books/anti_book.jsonl`

- [x] **Batch18 complete**

Target rows:

```jsonl
{"opening":"云月","family":"indirect","black3":"i8","white4":"j8","black5":"g9","verdict":"black_advantage","source":"white_surprise_target_batch18","verified":false}
{"opening":"云月","family":"indirect","black3":"i8","white4":"j8","black5":"k7","verdict":"black_advantage","source":"white_surprise_target_batch18","verified":false}
{"opening":"云月","family":"indirect","black3":"i8","white4":"j8","black5":"j9","verdict":"balanced","source":"white_surprise_target_batch18","verified":false}
{"opening":"云月","family":"indirect","black3":"i8","white4":"h7","black5":"g9","verdict":"black_advantage","source":"white_surprise_target_batch18","verified":false}
{"opening":"云月","family":"indirect","black3":"i8","white4":"g8","black5":"g10","verdict":"black_advantage","source":"white_surprise_target_batch18","verified":false}
{"opening":"云月","family":"indirect","black3":"i8","white4":"g8","black5":"j9","verdict":"black_advantage","source":"white_surprise_target_batch18","verified":false}
```

### Task 19: Batch19 Sweep

**Files:**
- Create: `data/books/opening_26_target_batch19.jsonl`
- Create: `data/books/white_surprise_book_batch19_pending.jsonl`
- Create: `data/books/white_surprise_book_batch19_audit.jsonl`
- Create: `data/selfplay/jobs_white_surprise_batch19_confirm.jsonl`
- Create as needed: `data/selfplay/white_surprise_batch19_confirm.jsonl`, `data/selfplay/white_surprise_batch19_reconfirm.jsonl`, `data/selfplay/white_surprise_batch19_final_confirm.jsonl`
- Create reports under: `data/reports/white_surprise_batch19_*`
- Modify after red test: `tests/test_opening_book.py`, `data/books/anti_book.jsonl`

- [x] **Batch19 complete**

Target rows:

```jsonl
{"opening":"云月","family":"indirect","black3":"i8","white4":"g8","black5":"h9","verdict":"balanced","source":"white_surprise_target_batch19","verified":false}
{"opening":"云月","family":"indirect","black3":"i8","white4":"g8","black5":"j7","verdict":"balanced","source":"white_surprise_target_batch19","verified":false}
{"opening":"云月","family":"indirect","black3":"i8","white4":"h9","black5":"g7","verdict":"balanced","source":"white_surprise_target_batch19","verified":false}
{"opening":"浦月","family":"indirect","black3":"i7","white4":"g9","black5":"j9","verdict":"black_advantage","source":"white_surprise_target_batch19","verified":false}
{"opening":"浦月","family":"indirect","black3":"i7","white4":"g9","black5":"h7","verdict":"balanced","source":"white_surprise_target_batch19","verified":false}
{"opening":"浦月","family":"indirect","black3":"i7","white4":"g9","black5":"h9","verdict":"balanced","source":"white_surprise_target_batch19","verified":false}
```

### Task 20: Batch20 Sweep

**Files:**
- Create: `data/books/opening_26_target_batch20.jsonl`
- Create: `data/books/white_surprise_book_batch20_pending.jsonl`
- Create: `data/books/white_surprise_book_batch20_audit.jsonl`
- Create: `data/selfplay/jobs_white_surprise_batch20_confirm.jsonl`
- Create as needed: `data/selfplay/white_surprise_batch20_confirm.jsonl`, `data/selfplay/white_surprise_batch20_reconfirm.jsonl`, `data/selfplay/white_surprise_batch20_final_confirm.jsonl`
- Create reports under: `data/reports/white_surprise_batch20_*`
- Modify after red test: `tests/test_opening_book.py`, `data/books/anti_book.jsonl`

- [x] **Batch20 complete**

Target rows:

```jsonl
{"opening":"岚月","family":"indirect","black3":"i6","white4":"i10","black5":"g9","verdict":"black_advantage","source":"white_surprise_target_batch20","verified":false}
{"opening":"岚月","family":"indirect","black3":"i6","white4":"i10","black5":"h6","verdict":"balanced","source":"white_surprise_target_batch20","verified":false}
{"opening":"岚月","family":"indirect","black3":"i6","white4":"j8","black5":"h10","verdict":"black_advantage","source":"white_surprise_target_batch20","verified":false}
{"opening":"岚月","family":"indirect","black3":"i6","white4":"j8","black5":"k7","verdict":"black_advantage","source":"white_surprise_target_batch20","verified":false}
{"opening":"岚月","family":"indirect","black3":"i6","white4":"h9","black5":"j9","verdict":"black_advantage","source":"white_surprise_target_batch20","verified":false}
{"opening":"岚月","family":"indirect","black3":"i6","white4":"g9","black5":"j9","verdict":"black_advantage","source":"white_surprise_target_batch20","verified":false}
```

### Task 21: Batch21 Sweep

**Files:**
- Create: `data/books/opening_26_target_batch21.jsonl`
- Create: `data/books/white_surprise_book_batch21_pending.jsonl`
- Create: `data/books/white_surprise_book_batch21_audit.jsonl`
- Create: `data/selfplay/jobs_white_surprise_batch21_confirm.jsonl`
- Create as needed: `data/selfplay/white_surprise_batch21_confirm.jsonl`, `data/selfplay/white_surprise_batch21_reconfirm.jsonl`, `data/selfplay/white_surprise_batch21_final_confirm.jsonl`
- Create reports under: `data/reports/white_surprise_batch21_*`
- Modify after red test: `tests/test_opening_book.py`, `data/books/anti_book.jsonl`

- [x] **Batch21 complete**

Target rows:

```jsonl
{"opening":"岚月","family":"indirect","black3":"i6","white4":"g9","black5":"k8","verdict":"black_advantage","source":"white_surprise_target_batch21","verified":false}
{"opening":"银月","family":"indirect","black3":"h7","white4":"h9","black5":"i7","verdict":"balanced","source":"white_surprise_target_batch21","verified":false}
{"opening":"银月","family":"indirect","black3":"h7","white4":"h9","black5":"j9","verdict":"balanced","source":"white_surprise_target_batch21","verified":false}
{"opening":"明星","family":"indirect","black3":"h6","white4":"h9","black5":"i7","verdict":"balanced","source":"white_surprise_target_batch21","verified":false}
{"opening":"明星","family":"indirect","black3":"h6","white4":"h9","black5":"j6","verdict":"balanced","source":"white_surprise_target_batch21","verified":false}
{"opening":"明星","family":"indirect","black3":"h6","white4":"h9","black5":"j8","verdict":"balanced","source":"white_surprise_target_batch21","verified":false}
```

### Task 22: Batch22 Sweep

**Files:**
- Create: `data/books/opening_26_target_batch22.jsonl`
- Create: `data/books/white_surprise_book_batch22_pending.jsonl`
- Create: `data/books/white_surprise_book_batch22_audit.jsonl`
- Create: `data/selfplay/jobs_white_surprise_batch22_confirm.jsonl`
- Create as needed: `data/selfplay/white_surprise_batch22_confirm.jsonl`, `data/selfplay/white_surprise_batch22_reconfirm.jsonl`, `data/selfplay/white_surprise_batch22_final_confirm.jsonl`
- Create reports under: `data/reports/white_surprise_batch22_*`
- Modify after red test: `tests/test_opening_book.py`, `data/books/anti_book.jsonl`

- [x] **Batch22 complete**

Target rows:

```jsonl
{"opening":"明星","family":"indirect","black3":"h6","white4":"h9","black5":"j9","verdict":"balanced","source":"white_surprise_target_batch22","verified":false}
{"opening":"明星","family":"indirect","black3":"h6","white4":"g9","black5":"j8","verdict":"black_advantage","source":"white_surprise_target_batch22","verified":false}
{"opening":"斜月","family":"indirect","black3":"g7","white4":"h9","black5":"j9","verdict":"black_advantage","source":"white_surprise_target_batch22","verified":false}
{"opening":"斜月","family":"indirect","black3":"g7","white4":"h9","black5":"g9","verdict":"balanced","source":"white_surprise_target_batch22","verified":false}
{"opening":"斜月","family":"indirect","black3":"g7","white4":"h9","black5":"i8","verdict":"balanced","source":"white_surprise_target_batch22","verified":false}
{"opening":"斜月","family":"indirect","black3":"g7","white4":"i10","black5":"f8","verdict":"black_advantage","source":"white_surprise_target_batch22","verified":false}
```

### Task 23: Batch23 Sweep

**Files:**
- Create: `data/books/opening_26_target_batch23.jsonl`
- Create: `data/books/white_surprise_book_batch23_pending.jsonl`
- Create: `data/books/white_surprise_book_batch23_audit.jsonl`
- Create: `data/selfplay/jobs_white_surprise_batch23_confirm.jsonl`
- Create as needed: `data/selfplay/white_surprise_batch23_confirm.jsonl`, `data/selfplay/white_surprise_batch23_reconfirm.jsonl`, `data/selfplay/white_surprise_batch23_final_confirm.jsonl`
- Create reports under: `data/reports/white_surprise_batch23_*`
- Modify after red test: `tests/test_opening_book.py`, `data/books/anti_book.jsonl`

- [x] **Batch23 complete**

Target rows:

```jsonl
{"opening":"斜月","family":"indirect","black3":"g7","white4":"g9","black5":"f10","verdict":"black_advantage","source":"white_surprise_target_batch23","verified":false}
{"opening":"斜月","family":"indirect","black3":"g7","white4":"g8","black5":"i7","verdict":"balanced","source":"white_surprise_target_batch23","verified":false}
{"opening":"名月","family":"indirect","black3":"g6","white4":"h9","black5":"j9","verdict":"black_advantage","source":"white_surprise_target_batch23","verified":false}
{"opening":"名月","family":"indirect","black3":"g6","white4":"h9","black5":"i8","verdict":"balanced","source":"white_surprise_target_batch23","verified":false}
{"opening":"名月","family":"indirect","black3":"g6","white4":"i10","black5":"i8","verdict":"black_advantage","source":"white_surprise_target_batch23","verified":false}
{"opening":"名月","family":"indirect","black3":"g6","white4":"i8","black5":"i6","verdict":"black_advantage","source":"white_surprise_target_batch23","verified":false}
```

---

## Final Completion Check

After Task 23 is complete, run:

```powershell
python -m pytest -q
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'white_surprise_book.py|selfplay.py|triage_selfplay.py|batch1[6-9]|batch2[0-3]' } | Select-Object ProcessId,Name,CommandLine,CreationDate,ParentProcessId
```

Then summarize:

- total batches completed,
- total new Anti-Book rows added,
- any surviving Study Only branches,
- final candidate pool count.
