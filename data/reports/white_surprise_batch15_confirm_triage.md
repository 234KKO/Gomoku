# White Surprise Batch15 Confirm Triage

Input: `data/selfplay/white_surprise_batch15_confirm.jsonl`

Total jobs: 5

Stop counts:

- `forced_mate`: 4
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 0
- Black forced mate: 4
- No forced mate seen: 1

## Promising

No white-side counterexample was found.

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8i9j10h11j9j11` | `-620` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9j9j8k7i8` | black-to-move `+M47` |
| `h8i9j10h11j9i11` | black-to-move `+M41` |
| `h8i9j9j8k7j7` | black-to-move `+M31` |
| `h8i9j10h11j9i8` | black-to-move `+M55` |
