# Selfplay Experiment Rollup

Inputs:

- `data/books/opening_26_candidates.jsonl`
- `data/selfplay/*.jsonl`
- `data/books/counter_book.jsonl`
- `data/books/counter_book_pending.jsonl`

## Candidate Scope

Current candidate loader scope:

- Total candidate jobs: 264
- Covered openings: 21
- Missing openings: 5 (`溪月`, `雨月`, `丘月`, `游星`, `彗星`)

Verdict counts:

| Verdict | Jobs |
| --- | ---: |
| `black_win` | 131 |
| `balanced` | 53 |
| `black_advantage` | 49 |
| `black_loss` | 15 |
| `black_disadvantage` | 12 |
| `unknown` | 4 |

## Completed Work

| Group | First Pass | Result |
| --- | ---: | --- |
| `black_loss` + `black_disadvantage` | 27/27 | 4 promoted, 4 study survivors |
| `balanced` | 53/53 | 0 promoted, 1 close survivor |
| `black_advantage` | 49/49 | 0 promoted, 1 pending strong line |
| `unknown` | 4/4 | 1 promoted |
| `black_win` | 131/131 | 0 counterexamples, 1 poor survivor |

## Promoted Counter-Book Lines

These are in `data/books/counter_book.jsonl`.

| Prefix | Reply | Final Eval | Verification |
| --- | --- | --- | --- |
| `h8i9h6i10h7` | `h9` | `+M23` | `data/selfplay/candidates_final_verify.jsonl` |
| `h8i9g7i10f7` | `h11` | `+M31` | `data/selfplay/candidates_final_verify.jsonl` |
| `h8i9g7g9f6` | `i10` | `+M33` | `data/selfplay/candidates_final_verify.jsonl` |
| `h8i9i7g9j6` | `g10` | `+M33` | `data/selfplay/candidates_final_verify.jsonl` |
| `h8h9h6i10i8` | `g8` | `+M23` | `data/selfplay/unknown_final_verify.jsonl` |

## Pending Strong Line

This is in `data/books/counter_book_pending.jsonl`, not the official counter book.

| Prefix | Reply | Why Pending |
| --- | --- | --- |
| `h8i9g7g9f10` | `i10` | first white eval is `762`; deeper selfplay reaches `j9 +M87` after black `i11` |

## Priority Deep Runs

Written to `data/selfplay/jobs_deeper_priority.jsonl`.

| Prefix | Reason |
| --- | --- |
| `h8i9g7g9f10` | strongest pending line; check whether longer time upgrades the first white reply |
| `h8i9i8g8h9` | closest balanced survivor after confirm, last eval `-59` |
| `h8i9j6g8i7` | closest loss/disadvantage survivor after confirm, last eval `-88` |
| `h8h9h6i10j8` | second closest loss/disadvantage survivor after confirm, last eval `-108` |

Run:

```powershell
python selfplay.py --jobs data/selfplay/jobs_deeper_priority.jsonl --output data/selfplay/deeper_priority.jsonl --report data/reports/deeper_priority.md
```

Latest result: see `data/reports/deeper_priority_triage.md`.

## Black Win Completed

`black_win` is now fully scanned.

Combined full result:

- Jobs sampled: 131/131
- White forced mate: 0
- Black forced loss: 0
- White forced loss: 78
- Black forced mate: 52
- No forced mate seen: 1

The only survivor was `h8h9j10i8j7`, but it ended at `-766`, so it is not a promotion candidate.

Full report: `data/reports/candidates_black_win_all_131_triage.md`.

First ordered sample:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 20
- Black forced mate: 9
- No forced mate seen: 1

The only survivor was `h8h9j10i8j7`, but it ended at `-766`, so it is not a promotion candidate.

Report: `data/reports/candidates_black_win_30_triage.md`.

Stratified sample:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 18
- Black forced mate: 14
- No forced mate seen: 0

Report: `data/reports/candidates_black_win_stratified_32_triage.md`.

Remaining pass:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 40
- Black forced mate: 29
- No forced mate seen: 0

Report: `data/reports/candidates_black_win_remaining_69_triage.md`.
