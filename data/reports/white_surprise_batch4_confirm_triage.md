# White Surprise Batch4 Confirm Triage

Input: `data/selfplay/white_surprise_batch4_confirm.jsonl`

Total jobs: 7

Stop counts:

- `forced_loss`: 3
- `forced_mate`: 2
- `max_plies`: 2

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 3
- Black forced mate: 2
- No forced mate seen: 2

## Promising

No white-side counterexample was found.

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8i9g7h9g10g8` | `-219` |
| `h8i9g7h9i10f8` | `-610` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9h6i10h9h10` | black-to-move `+M41` |
| `h8i9j10h10g11h11` | white-to-move `-M58` |
| `h8i9g7h9i10g8` | white-to-move `-M42` |
| `h8i9j10h10g9g8` | white-to-move `-M84` |
| `h8i9g7h9i10j7` | black-to-move `+M43` |
