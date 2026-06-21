# Think Mode Design

## Goal

Add selectable thinking modes so the app can trade speed and extra safety checks intentionally:

- **Rapfi 模仿**: match `gomoku-calculator-master`/Rapfi behavior as closely as possible.
- **快速战斗**: imitate `gomoku-calculator-master` for practical, fast play.
- **稳健战斗**: default mode for automatic play under a practical time limit.
- **深度分析**: slower research mode for review, opening mining, and hard positions.

The key idea is not to make the engine weaker. It is to avoid spending deep verification time on positions where a fast path is already reliable, and reserve heavier checks for risky positions.

## Background

`gomoku-calculator-master` is fast mainly because its normal play path is light:

1. Keep Rapfi loaded in a persistent worker.
2. Send the current board.
3. Ask Rapfi for the best move with a short turn time.
4. Use the returned move.

Its default settings include a 5000 ms turn time and `nbest = 1`. It does not run the same external poison-check and two-ply verification pipeline after every move.

The current Python app is safer but heavier:

1. Local tactical guard.
2. Opening book lookup.
3. Rapfi analysis.
4. Poison check over candidates.
5. Two-ply verification.
6. Expanded candidate rescue when all checked candidates lose.
7. Final tactical replacement check.

That extra review is useful, but it is too expensive for every ordinary move in a timed game.

## Modes

| Mode | Purpose | Engine Budget | Hard Budget | Poison Check | Recommended Use |
| --- | --- | ---: | ---: | --- | --- |
| Rapfi 模仿 | pure Rapfi baseline, closest to gomoku-calculator | 5000 ms | 9000 ms | none | comparing against Rapfi/gomoku-calculator |
| Rapfi 限时深算 | pure Rapfi near a 20 second judge limit | 17500 ms | 19500 ms | none | strongest timed games under a 20 second limit |
| 快速战斗 | fast practical play with cheap safeguards | 5000 ms | 9000 ms | light | timed games where speed matters |
| 稳健战斗 | balanced automatic play | 7000 ms | 18000 ms | adaptive | default automatic play |
| 深度分析 | review and research | 17000 ms or more | configurable / long | full | analysis, opening work, difficult positions |

## Rapfi Imitation Flow

Rapfi imitation should avoid app-side strategy as much as possible:

1. If black to move on an empty board, return the center immediately.
2. Run Rapfi once with about 5000 ms.
3. Reject only illegal or occupied moves at the final move validation layer.
4. Use Rapfi's returned move directly.

This mode intentionally skips opening book, local threat-guard replacement, poison checks, two-ply verification, and expanded candidate rescue. Its purpose is to create a clean baseline close to `gomoku-calculator-master`.

## Rapfi Timed Deep Flow

Rapfi timed deep uses the same pure-engine policy as Rapfi imitation, but gives Rapfi a larger budget for strong timed games:

1. If black to move on an empty board, return the center immediately.
2. Run Rapfi once with about 17500 ms.
3. Keep the hard app budget under 20000 ms so there is still time for detection, UI update, and clicking.
4. Reject only illegal or occupied moves at the final move validation layer.
5. Use Rapfi's returned move directly.

This mode is intended for opponents where five-second quick play is not enough. It should not enable opening book, local threat-guard replacement, poison checks, two-ply verification, or expanded candidate rescue by default, because those features make the result less comparable to direct Rapfi play and can steal time from the engine.

## Fast Battle Flow

Fast battle should follow a light path:

1. If black to move on an empty board, return the center immediately.
2. If there is an immediate local win, play it.
3. If there is exactly one forced defense, play it.
4. If the opening book has a move, play it.
5. Run Rapfi once with about 5000 ms.
6. Reject only illegal, occupied, or anti-book moves.
7. Use Rapfi's returned move directly in normal positions.
8. Run only a very light poison check when there is an obvious danger signal.

Fast battle should not run expanded candidate rescue or full two-ply verification by default. Otherwise it stops resembling `gomoku-calculator-master`.

## Balanced Battle Flow

Balanced battle should be the default automatic-play mode:

1. Empty-board black center, local win, forced defense, and opening book still return immediately.
2. Rapfi gets about 7000 ms.
3. If the top move passes a light poison/two-ply check and its score is not negative, return early.
4. If the top move is forced-mate poisoned, has a clearly poor two-ply score, or triggers a tactical danger signal, check the next candidates.
5. Expanded candidate rescue is allowed only when normal candidates all fail.
6. The hard budget should be about 18000 ms so the app does not drift past a 20 second judge limit.

This mode keeps most of the current intelligence while avoiding slow full verification on low-risk moves.

## Deep Analysis Flow

Deep analysis keeps the current conservative behavior:

1. Longer Rapfi budget.
2. Full candidate poison checks.
3. Two-ply verification.
4. Expanded candidate rescue.
5. Longest-survival fallback if every candidate loses.

This mode is for review and research. It should not be the default for timed automatic play.

## Configuration Shape

Use a small config object instead of scattering mode checks throughout the code:

```python
@dataclass(frozen=True)
class ThinkModeConfig:
    key: str
    label: str
    engine_timeout_ms: int
    total_budget_ms: int
    poison_style: str
    max_poison_candidates: int
    allow_expanded_poison_check: bool
```

Suggested configs:

```python
THINK_MODE_CONFIGS = {
    "rapfi": ThinkModeConfig(
        key="rapfi",
        label="Rapfi 模仿",
        engine_timeout_ms=5000,
        total_budget_ms=9000,
        poison_style="none",
        max_poison_candidates=0,
        allow_expanded_poison_check=False,
    ),
    "rapfi_timed": ThinkModeConfig(
        key="rapfi_timed",
        label="Rapfi 限时深算",
        engine_timeout_ms=17500,
        total_budget_ms=19500,
        poison_style="none",
        max_poison_candidates=0,
        allow_expanded_poison_check=False,
    ),
    "fast": ThinkModeConfig(
        key="fast",
        label="快速战斗",
        engine_timeout_ms=5000,
        total_budget_ms=9000,
        poison_style="light",
        max_poison_candidates=1,
        allow_expanded_poison_check=False,
    ),
    "balanced": ThinkModeConfig(
        key="balanced",
        label="稳健战斗",
        engine_timeout_ms=7000,
        total_budget_ms=18000,
        poison_style="adaptive",
        max_poison_candidates=3,
        allow_expanded_poison_check=True,
    ),
    "deep": ThinkModeConfig(
        key="deep",
        label="深度分析",
        engine_timeout_ms=17000,
        total_budget_ms=30000,
        poison_style="full",
        max_poison_candidates=3,
        allow_expanded_poison_check=True,
    ),
}
```

The exact values can be tuned after real games, but these are good starting points.

## UI

Add a "思考模式" setting with three choices:

- Rapfi 模仿
- Rapfi 限时深算
- 快速战斗
- 稳健战斗
- 深度分析

Default: **稳健战斗**.

The thinking status should include the mode and budget:

```text
思考中：快速战斗，预算 5.0s / 硬上限 9.0s
```

The labels should make the risk clear:

- 快速战斗: speed-first practical play.
- Rapfi 模仿: pure Rapfi baseline, closest to gomoku-calculator.
- Rapfi 限时深算: pure Rapfi with a near-20-second timed-game budget.
- 稳健战斗: recommended default.
- 深度分析: research mode, may be too slow for timed play.

## Implementation Notes

`_compute_recommendation` should get the active mode config early:

```python
mode = self._think_mode_config()
deadline = time.perf_counter() + mode.total_budget_ms / 1000
```

Then use the config for:

- engine timeout
- progress bar maximum
- whether full poison check runs
- how many candidates are checked
- whether expanded candidate rescue is allowed

The existing empty-board black-center shortcut stays before any expensive analysis.

## Risk Rules

Fast battle should still keep cheap tactical intelligence:

- immediate win
- unique forced defense
- opening book hit
- anti-book rejection
- invalid or occupied move rejection

It should skip expensive checks unless a clear danger signal appears. A danger signal can be:

- opponent sees forced mate after the engine move
- engine result is invalid or blocked by anti-book
- final tactical replacement differs from engine move and needs a light poison check

Balanced and deep modes can keep more of the current verification pipeline.

## Tests

Add tests for these behaviors:

1. Rapfi imitation ignores opening book and uses the engine.
2. Rapfi imitation keeps Rapfi's move over local threat-guard replacement.
3. Fast battle returns center on empty black board without calling engine.
4. Fast battle uses opening book before engine.
5. Fast battle ordinary position calls the engine once and skips expanded poison rescue.
6. Fast battle still takes immediate local wins.
7. Fast battle still makes a unique forced defense.
8. Balanced battle returns early when the first candidate is safe and non-negative.
9. Balanced battle continues to later candidates when the first candidate is forced-mate poisoned.
10. Balanced battle allows expanded candidate rescue when normal candidates all lose.
11. Deep analysis keeps full poison checking behavior.
12. UI mode selection changes the config used by `_compute_recommendation`.

## Rollout Plan

1. Add `ThinkModeConfig` and mode constants.
2. Add the UI setting and default it to "稳健战斗".
3. Thread the selected config into `_compute_recommendation`.
4. Implement fast battle's light path.
5. Preserve current behavior under deep analysis.
6. Adjust balanced mode to use adaptive early return and an 18000 ms hard budget.
7. Add logging for mode, engine timeout, total elapsed time, poison-check path, and final source.
8. Run the full test suite.
9. Play a small batch of real games and tune the budgets.

## Recommendation

Implement all four modes, but make **稳健战斗** the default.

Use **Rapfi 模仿** when the goal is to compare against `gomoku-calculator-master` or the standalone Rapfi engine. Use **快速战斗** when the goal is quick Rapfi-driven play with only cheap tactical safeguards. Use **深度分析** for non-timed study, not for automatic play under a judge clock.
