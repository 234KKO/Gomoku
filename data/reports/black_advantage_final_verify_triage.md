# Black Advantage Final Verify Triage

Input: `data/selfplay/black_advantage_final_verify.jsonl`

Total jobs: 1

Signal counts after checking the side to move on the final eval:

- White forced mate: 1

## Result

`h8i9g7g9f10` again held up under deeper verification.

The first white reply `i10` was not an immediate mate signal; it evaluated to `269`.
After black selected `i11` with eval `-1256`, white found `j9` with `+M49`.

## Pending Counter-Book Reply

This was written to `data/books/counter_book_pending.jsonl` with `verified:false`.

| Prefix | Reply | First White Eval | Black Reply | Black Eval | White Follow-Up |
| --- | --- | ---: | --- | ---: | --- |
| `h8i9g7g9f10` | `i10` | `269` | `i11` | `-1256` | `j9 +M49` |

## Promotion Note

Do not promote this to `counter_book.jsonl` automatically. It is strong, but different from the promoted lines because white's first analysis is not `+M`; the forced mate appears only after a short selfplay continuation.
