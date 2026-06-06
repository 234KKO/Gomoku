# Candidates Unknown All Auto Triage

Input: `data/selfplay/candidates_unknown_all.jsonl`

Total jobs: 4

Stop counts:

- `forced_mate`: 3
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 1
- Black forced loss: 0
- White forced loss: 0
- Black forced mate: 2
- No forced mate seen: 1

## Promising

| Prefix | First Reply | Signal |
| --- | --- | --- |
| `h8h9h6i10i8` | `g8` | white-to-move `+M25` |

## Study Only

| Prefix | Last Eval |
| --- | ---: |
| `h8i9g7i10g9` | `-434` |

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9j8h7i8` | black-to-move `+M59` |
| `h8i9g7g9h9` | black-to-move `+M35` |
