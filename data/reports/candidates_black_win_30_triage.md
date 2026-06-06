# Candidates Black Win 30 Triage

Input: `data/selfplay/candidates_black_win_30.jsonl`

Total jobs: 30

Stop counts:

- `forced_loss`: 20
- `forced_mate`: 9
- `max_plies`: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 20
- Black forced mate: 9
- No forced mate seen: 1

## Result

No white-side counterexample was found in this first `black_win` sample.

Do not promote anything from this batch to `counter_book.jsonl` or `counter_book_pending.jsonl`.

## Study Only

This was the only line that reached the ply cap, but the final eval is still very poor for white.

| Prefix | Last Eval |
| --- | ---: |
| `h8h9j10i8j7` | `-766` |

## Avoid For Now

These produced forced-mate signals against white in the first pass.

| Prefix | Signal |
| --- | --- |
| `h8h9h10i10g8` | white-to-move `-M56` |
| `h8h9h10i10g9` | black-to-move `+M27` |
| `h8h9h10i10i9` | black-to-move `+M35` |
| `h8h9h10j10f8` | white-to-move `-M32` |
| `h8h9h10j10g9` | white-to-move `-M36` |
| `h8h9h10h11g7` | white-to-move `-M36` |
| `h8h9h10h11i9` | white-to-move `-M22` |
| `h8h9h10j9f8` | white-to-move `-M34` |
| `h8h9h10j9g9` | white-to-move `-M22` |
| `h8h9h10j9i9` | white-to-move `-M26` |
| `h8h9j10i8i9` | black-to-move `+M29` |
| `h8h9j10i8j9` | black-to-move `+M27` |
| `h8h9j10g7i9` | black-to-move `+M25` |
| `h8h9j10g7i11` | white-to-move `-M38` |
| `h8h9j10g8i9` | white-to-move `-M40` |
| `h8h9j10g8i10` | white-to-move `-M24` |
| `h8h9i9i8g7` | white-to-move `-M34` |
| `h8h9i9i8i7` | black-to-move `+M51` |
| `h8h9i9i8j7` | white-to-move `-M28` |
| `h8h9i9j7g7` | white-to-move `-M28` |
| `h8h9i9j7i7` | white-to-move `-M52` |
| `h8h9i9j7i8` | white-to-move `-M24` |
| `h8h9j9j8i7` | white-to-move `-M36` |
| `h8h9j9g8i10` | black-to-move `+M33` |
| `h8h9j9g7i8` | white-to-move `-M30` |
| `h8h9j9g7i10` | white-to-move `-M28` |
| `h8h9j9j10i7` | black-to-move `+M27` |
| `h8h9j9j10i8` | white-to-move `-M36` |
| `h8h9j8g8i10` | black-to-move `+M41` |
