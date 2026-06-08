# White Surprise Survivor Deep Confirm Triage

Input: `data/selfplay/white_surprise_survivor_deep_confirm.jsonl`

Total jobs: 3

Stop counts:

- `forced_mate`: 2
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 0
- Black forced mate: 2
- No forced mate seen: 1

## Promising

No white-side counterexample was found.

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8h9j10i9g9i7` | `-682` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8h9j10i9i8j8` | black-to-move `+M55` |
| `h8h9j10i9i8j9` | black-to-move `+M41` |
