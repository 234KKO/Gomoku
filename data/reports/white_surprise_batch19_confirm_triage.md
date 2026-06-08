# White Surprise Batch19 Confirm Triage

Input: `data/selfplay/white_surprise_batch19_confirm.jsonl`

Total jobs: 4

Stop counts:

- `forced_loss`: 2
- `forced_mate`: 1
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 2
- Black forced mate: 1
- No forced mate seen: 1

## Promising

No white-side counterexample was found.

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8i9i8g8j7j8` | `-581` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9i7g9h7g8` | black-to-move `+M31` |
| `h8i9i8h9g7g9` | white-to-move `-M58` |
| `h8i9i7g9h7f8` | white-to-move `-M70` |
