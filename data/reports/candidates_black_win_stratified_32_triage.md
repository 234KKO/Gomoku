# Candidates Black Win Stratified 32 Triage

Input: `data/selfplay/candidates_black_win_stratified_32.jsonl`

Total jobs: 32

Stop counts:

- `forced_loss`: 18
- `forced_mate`: 14

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 0
- White forced loss: 18
- Black forced mate: 14
- No forced mate seen: 0

## Result

No white-side counterexample was found in this stratified `black_win` sample.

Do not promote anything from this batch to `counter_book.jsonl` or `counter_book_pending.jsonl`.

## Coverage

This sample covered the 16 remaining `black_win` openings that were not covered by the first ordered 30-run sample, with two jobs per opening.

## Avoid For Now

Every sampled line produced a forced-mate signal against white.

| Prefix | Signal |
| --- | --- |
| `h8h9j8g7i8` | white-to-move `-M54` |
| `h8h9j8i9i7` | white-to-move `-M18` |
| `h8h9h7h10i8` | white-to-move `-M30` |
| `h8h9h7i10g8` | white-to-move `-M24` |
| `h8h9j7i10g8` | black-to-move `+M21` |
| `h8h9j7g7i6` | black-to-move `+M59` |
| `h8h9h6i7i6` | white-to-move `-M54` |
| `h8h9h6h7i7` | white-to-move `-M26` |
| `h8h9i6i10g8` | black-to-move `+M33` |
| `h8h9i6g7i7` | white-to-move `-M46` |
| `h8i9j9k8h7` | white-to-move `-M32` |
| `h8i9j9h7i10` | black-to-move `+M21` |
| `h8i9j7j8i7` | black-to-move `+M25` |
| `h8i9j7h7j6` | black-to-move `+M45` |
| `h8i9j8h7i7` | white-to-move `-M36` |
| `h8i9j8h6i8` | white-to-move `-M28` |
| `h8i9j6h9i7` | white-to-move `-M30` |
| `h8i9j6h9j9` | black-to-move `+M55` |
| `h8i9i8h7g10` | white-to-move `-M32` |
| `h8i9i8h9g8` | black-to-move `+M47` |
| `h8i9i7h7j8` | black-to-move `+M31` |
| `h8i9i7h6j7` | white-to-move `-M34` |
| `h8i9i6j8h7` | white-to-move `-M22` |
| `h8i9i6h9g9` | black-to-move `+M29` |
| `h8i9h7h6i8` | white-to-move `-M32` |
| `h8i9h7g8i8` | black-to-move `+M37` |
| `h8i9h6h7f8` | white-to-move `-M54` |
| `h8i9h6h7i7` | black-to-move `+M39` |
| `h8i9g7g9f8` | white-to-move `-M40` |
| `h8i9g7g8f7` | black-to-move `+M41` |
| `h8i9g6i10e8` | black-to-move `+M41` |
| `h8i9g6j7h6` | white-to-move `-M40` |
