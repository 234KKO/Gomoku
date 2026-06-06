# Deeper Priority Triage

Input: `data/selfplay/deeper_priority.jsonl`

Total jobs: 4

Stop counts:

- `forced_mate`: 1
- `max_plies`: 3

Signal counts after checking the side to move on the final eval:

- White forced mate: 1
- No forced mate seen: 3

## Still Pending Strong

`h8i9g7g9f10` held up again under deeper search, but still does not match the strict promotion rule for `counter_book.jsonl` because the first white reply is not an immediate `+M`.

| Prefix | Reply | First White Eval | Black Reply | Black Eval | White Follow-Up |
| --- | --- | ---: | --- | ---: | --- |
| `h8i9g7g9f10` | `i10` | `762` | `i11` | `-1088` | `j9 +M87` |

Keep it in `data/books/counter_book_pending.jsonl`.

## Study Survivors

These reached the ply cap without a forced mate. They are playable-looking study lines, not counter-book promotions.

| Prefix | Last Eval |
| --- | ---: |
| `h8i9j6g8i7` | `-79` |
| `h8h9h6i10j8` | `-120` |
| `h8i9i8g8h9` | `-150` |

## Next Step

Run a small first pass over `black_win` candidates before spending more time on these survivors.
