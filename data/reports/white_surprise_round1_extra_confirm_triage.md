# White Surprise Round1 Extra Confirm Triage

Input: `data/selfplay/white_surprise_round1_extra_confirm.jsonl`

Total jobs: 3

Stop counts:

- `forced_loss`: 1
- `forced_mate`: 1
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 1
- White forced loss: 0
- Black forced mate: 1
- No forced mate seen: 1

## Promising

| Prefix | First Reply | Signal |
| --- | --- | --- |
| `h8i9h6i10h7h9` | `h5` | black-to-move `-M22` |

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8i9g7h9g10g8` | `-702` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9j10h10k7i11` | black-to-move `+M21` |
