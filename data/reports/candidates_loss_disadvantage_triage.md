# Candidates Loss/Disadvantage Triage

Input: `data/selfplay/candidates_loss_disadvantage.jsonl`

Total jobs: 27

Stop counts:

- `max_plies`: 17
- `forced_loss`: 5
- `forced_mate`: 5

Signal counts after checking the side to move on the final eval:

- White forced mate: 4
- White forced loss: 5
- Black forced mate: 1
- No forced mate seen: 17

## First Retry

These positions produced a white-to-move `+M` during selfplay and should be re-run with a larger per-move timeout before they are trusted:

| Prefix | Signal |
| --- | --- |
| `h8i9h6i10h7` | `+M29` on the first white reply |
| `h8i9g7i10f7` | `+M39` on the first white reply |
| `h8i9g7g9f6` | `+M37` on the first white reply |
| `h8i9i7g9j6` | `+M37` on the first white reply |

## Second Retry

These reached the ply cap without a forced mate and had the closest final evals:

| Prefix | Last Eval |
| --- | ---: |
| `h8i9j10h10k7` | `33` |
| `h8i9j6g8i7` | `-99` |
| `h8h9h6i10j8` | `-102` |
| `h8i9j6h9j8` | `-165` |

## Avoid For Now

These produced a white-side `-M` and should not be promoted without a separate deeper review:

| Prefix | Signal |
| --- | --- |
| `h8h9h6i10f8` | `-M38` on the first white reply |
| `h8h9h6i10g8` | `-M54` after 7 selfplay steps |
| `h8i9j6g9h6` | `-M54` after 5 selfplay steps |
| `h8i9h7h9i8` | `-M42` after 21 selfplay steps |
| `h8i9h6i10h9` | `-M30` after 23 selfplay steps |
| `h8i9i8h9h7` | black-to-move `+M27` after 18 selfplay steps |
