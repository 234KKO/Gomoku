# White Surprise Batch11 Confirm Triage

Input: `data/selfplay/white_surprise_batch11_confirm.jsonl`

Total jobs: 3

Stop counts:

- `forced_loss`: 1
- `forced_mate`: 1
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 1
- Black forced mate: 1
- No forced mate seen: 1

## Promising

No white-side counterexample was found.

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8i9j10h9i11h12` | `-804` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9j10h9j8j7` | black-to-move `+M41` |
| `h8i9j10h9i11g9` | white-to-move `-M38` |
