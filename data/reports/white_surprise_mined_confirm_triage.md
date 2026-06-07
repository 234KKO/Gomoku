# White Surprise Mined Confirm Triage

Input: `data/selfplay/white_surprise_mined_confirm.jsonl`

Total jobs: 9

Stop counts:

- `black_win`: 2
- `forced_loss`: 3
- `forced_mate`: 4

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 3
- Black forced mate: 6
- No forced mate seen: 0

## Promising

No white-side counterexample was found.

## Study Only

No no-mate survivors were found.

## Avoid For Now

| Prefix | Signal |
| --- | --- |
| `h8h9g9f10i8j8g7g6e7i9f7d7f8h10g11k7l6g10e10e8f9i10j10g8c9j11k12f6e9d9h6i5` | black-to-move `win` |
| `h8h9g9g7f10e11h10f8i10g10i8i9j8k8j10l10j9j7j12j11i11k13h12k9i12g12i13i14g11j14` | black-to-move `win` |
| `h8h9g10g9` | white-to-move `-M26` |
| `h8h9g10g8` | black-to-move `+M35` |
| `h8h9g10g8f7f9h7i9j9g6i7g7` | white-to-move `-M78` |
| `h8h9g10g8f7f9h7i9j9g6i7g7g5h6j6g9e9k7j8j7` | black-to-move `+M241` |
| `h8h9g10g8f7f9h7i9j9g6` | white-to-move `-M56` |
| `h8h9g10h10` | black-to-move `+M45` |
| `h8h9g10g8f7f9h7i9j9g6i7g9` | black-to-move `+M51` |
