# White Surprise Batch2 Confirm Triage

Input: `data/selfplay/white_surprise_batch2_confirm.jsonl`

Total jobs: 5

Stop counts:

- `forced_loss`: 2
- `forced_mate`: 2
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 2
- Black forced mate: 2
- No forced mate seen: 1

## Promising

No white-side counterexample was found.

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8i9j10h10k7i11` | `-406` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9j10h10k7j8` | black-to-move `+M25` |
| `h8i9j10h10k7k9` | white-to-move `-M44` |
| `h8i9j10h10i8i7` | white-to-move `-M38` |
| `h8i9j10h10i8g8` | black-to-move `+M25` |
