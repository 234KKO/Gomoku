# Candidates Black Advantage Triage

Input: `data/selfplay/candidates_black_advantage_all.jsonl`

Total jobs: 49

Stop counts:

- `max_plies`: 9
- `forced_mate`: 20
- `forced_loss`: 20

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- Black forced loss: 1
- White forced loss: 19
- Black forced mate: 20
- No forced mate seen: 9

## Promising But Not Ready

This line ended with black-to-move `-M50`, which is good for white. It is not ready for `counter_book.jsonl` because the mate appeared after a long selfplay continuation rather than on white's first reply.

| Prefix | First White Reply | Signal |
| --- | --- | --- |
| `h8i9g7g9f10` | `i10` | black-to-move `-M50` after 14 generated moves |

Confirm job written to `data/selfplay/jobs_black_advantage_promising_confirm.jsonl`.

## Avoid For Now

These produced forced-mate signals against white in the first pass:

| Prefix | Signal |
| --- | --- |
| `h8h9j9j8g10` | black-to-move `+M47` |
| `h8h9j9g8i8` | black-to-move `+M43` |
| `h8h9j8g8i9` | white-to-move `-M58` |
| `h8h9j8i10i9` | white-to-move `-M56` |
| `h8h9h7h6i8` | black-to-move `+M51` |
| `h8h9h7j8g8` | white-to-move `-M40` |
| `h8h9j7g8f7` | black-to-move `+M53` |
| `h8h9j7g7g9` | white-to-move `-M34` |
| `h8h9j7i9i7` | black-to-move `+M49` |
| `h8h9i6g10i9` | white-to-move `-M36` |
| `h8h9i6f7i8` | white-to-move `-M54` |
| `h8h9i6f7i10` | white-to-move `-M36` |
| `h8i9j9i8h10` | white-to-move `-M60` |
| `h8i9j9j8h7` | white-to-move `-M38` |
| `h8i9j9j8k7` | black-to-move `+M47` |
| `h8i9j7i5g9` | black-to-move `+M25` |
| `h8i9j7i5i10` | black-to-move `+M25` |
| `h8i9j7j8h10` | black-to-move `+M57` |
| `h8i9j8i8h9` | black-to-move `+M33` |
| `h8i9j8i8i10` | black-to-move `+M31` |
| `h8i9j8h7i10` | white-to-move `-M28` |
| `h8i9j8h7j9` | white-to-move `-M32` |
| `h8i9j8i7h7` | black-to-move `+M19` |
| `h8i9j8i7i10` | black-to-move `+M29` |
| `h8i9j6g8j7` | white-to-move `-M46` |
| `h8i9i8j8g9` | white-to-move `-M32` |
| `h8i9i8j8k7` | black-to-move `+M31` |
| `h8i9i8h7g9` | black-to-move `+M35` |
| `h8i9i8g8j9` | black-to-move `+M81` |
| `h8i9i7g9j9` | white-to-move `-M60` |
| `h8i9i6i10g9` | white-to-move `-M50` |
| `h8i9i6j8k7` | white-to-move `-M58` |
| `h8i9i6g9j9` | black-to-move `+M47` |
| `h8i9i6g9k8` | black-to-move `+M53` |
| `h8i9h6g9j8` | black-to-move `+M33` |
| `h8i9g7h9j9` | white-to-move `-M36` |
| `h8i9g7i10f8` | white-to-move `-M22` |
| `h8i9g6i10i8` | white-to-move `-M42` |
| `h8i9g6i8i6` | black-to-move `+M35` |

## Study Only

These reached the ply cap without a forced mate. The final evals are still poor for white, so they are not good promotion candidates.

| Prefix | Last Eval |
| --- | ---: |
| `h8i9i8g8g10` | `-444` |
| `h8i9i6j8h10` | `-539` |
| `h8i9g6h9j9` | `-587` |
| `h8i9i6h9j9` | `-588` |
| `h8h9j9j8g7` | `-608` |
| `h8h9j7i10i7` | `-637` |
| `h8i9j7h7i8` | `-646` |
| `h8i9j9i8j8` | `-760` |
| `h8h9i6i10i7` | `-1279` |
