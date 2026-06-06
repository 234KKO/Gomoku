# Balanced Survivors Confirm Triage

Input: `data/selfplay/balanced_survivors_confirm.jsonl`

Total jobs: 8

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- White forced loss: 1
- Black forced mate: 2
- No forced mate seen: 5

## Result

No balanced survivor is ready for `counter_book.jsonl`.

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8i9j10h9i10` | white-to-move `-M46` |
| `h8i9j10h11j9` | black-to-move `+M21` |
| `h8i9h6h9j6` | black-to-move `+M61` |

## Study Only

These reached the ply cap without a forced mate. Keep as study material, not book moves.

| Prefix | Last Eval |
| --- | ---: |
| `h8i9i8g8h9` | `-59` |
| `h8i9j10h11i8` | `-297` |
| `h8i9j10h11i11` | `-406` |
| `h8i9h6h9j8` | `-626` |
| `h8i9j10h9g9` | `-636` |
