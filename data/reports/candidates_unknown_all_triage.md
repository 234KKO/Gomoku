# Candidates Unknown Triage

Input: `data/selfplay/candidates_unknown_all.jsonl`

Total jobs: 4

Stop counts:

- `forced_mate`: 3
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 1
- White forced loss: 0
- Black forced loss: 0
- Black forced mate: 2
- No forced mate seen: 1

## Promising

This line ended immediately with white-to-move `+M25`, so it matches the strict counter-book promotion shape if it survives deeper confirmation.

| Prefix | First White Reply | Signal |
| --- | --- | --- |
| `h8h9h6i10i8` | `g8` | white-to-move `+M25` |

Confirm job written to `data/selfplay/jobs_unknown_promising_confirm.jsonl`.

## Avoid For Now

These produced forced-mate signals against white in the first pass:

| Prefix | Signal |
| --- | --- |
| `h8i9j8h7i8` | black-to-move `+M59` |
| `h8i9g7g9h9` | black-to-move `+M35` |

## Study Only

This reached the ply cap without a forced mate. The final eval is still poor for white, so it is not a promotion candidate right now.

| Prefix | Last Eval |
| --- | ---: |
| `h8i9g7i10g9` | `-434` |
