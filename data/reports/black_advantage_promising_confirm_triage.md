# Black Advantage Promising Confirm Triage

Input: `data/selfplay/black_advantage_promising_confirm.jsonl`

Total jobs: 1

Signal counts after checking the side to move on the final eval:

- Black forced loss: 1

## Result

`h8i9g7g9f10` again led to a black-to-move forced loss, this time `-M52` at ply 17.

This is good for white, but it is not ready for `counter_book.jsonl` yet because the first white reply `i10` is evaluated as `451`, not an immediate `+M`. The mate appears only after several engine-chosen continuations.

## Final Verify

Final deeper verification job written to `data/selfplay/jobs_black_advantage_final_verify.jsonl`.

| Prefix | First White Reply | Confirm Signal |
| --- | --- | --- |
| `h8i9g7g9f10` | `i10` | black-to-move `-M52` |
