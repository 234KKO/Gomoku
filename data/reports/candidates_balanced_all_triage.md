# Candidates Balanced Triage

Input: `data/selfplay/candidates_balanced_all.jsonl`

Total jobs: 53

Stop counts:

- `max_plies`: 33
- `forced_mate`: 7
- `forced_loss`: 13

Signal counts after checking the side to move on the final eval:

- White forced mate: 0
- White forced loss: 13
- Black forced mate: 7
- No forced mate seen: 33

## Result

No balanced candidate is ready for `counter_book.jsonl`.

## Avoid For Now

These produced forced-mate signals against white in the first pass:

| Prefix | Signal |
| --- | --- |
| `h8h9j10i9i8` | black-to-move `+M47` |
| `h8h9j10g8j9` | white-to-move `-M26` |
| `h8h9j9g8j10` | white-to-move `-M26` |
| `h8h9h7h6i9` | black-to-move `+M65` |
| `h8h9h7h6j8` | white-to-move `-M38` |
| `h8i9j10h9j9` | white-to-move `-M38` |
| `h8i9j10i7h10` | black-to-move `+M35` |
| `h8i9j10i7i8` | white-to-move `-M60` |
| `h8i9j10i7k9` | black-to-move `+M45` |
| `h8i9j10h11j8` | white-to-move `-M30` |
| `h8i9j9j8i7` | white-to-move `-M26` |
| `h8i9j6i7k7` | white-to-move `-M54` |
| `h8i9j6g8j8` | black-to-move `+M51` |
| `h8i9i8j8j9` | white-to-move `-M62` |
| `h8i9i7g9h9` | white-to-move `-M48` |
| `h8i9h7h9i7` | white-to-move `-M64` |
| `h8i9h6h9i7` | black-to-move `+M49` |
| `h8i9h6h9j9` | black-to-move `+M41` |
| `h8i9g7h9g9` | white-to-move `-M44` |
| `h8i9g7g8i7` | white-to-move `-M66` |

## Survivor Confirm Jobs

The closest no-mate survivors were written to `data/selfplay/jobs_balanced_survivors_confirm.jsonl`:

| Prefix | Last Eval |
| --- | ---: |
| `h8i9j10h9g9` | `-193` |
| `h8i9h6h9j8` | `-237` |
| `h8i9j10h9i10` | `-238` |
| `h8i9j10h11i11` | `-241` |
| `h8i9j10h11i8` | `-277` |
| `h8i9j10h11j9` | `-302` |
| `h8i9i8g8h9` | `-356` |
| `h8i9h6h9j6` | `-362` |
