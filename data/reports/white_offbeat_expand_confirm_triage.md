# White Offbeat Expand Confirm Triage

Input: `data/selfplay/white_offbeat_expand_confirm.jsonl`

Total jobs: 3

Stop counts:

- `forced_mate`: 1
- `max_plies`: 2

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 0
- Black forced mate: 1
- No forced mate seen: 2

## Promising

No white-side counterexample was found.

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8i9j10h10k7i11` | `-248` |
| `h8i9j10h10k7j8` | `-553` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9j10h10g11h11` | black-to-move `+M55` |
