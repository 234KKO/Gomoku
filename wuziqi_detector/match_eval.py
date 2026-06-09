import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from .counterbook import build_board, latest_eval_text
from .engine import MATCH_BUDGET_MS, EngineAnalysis, EngineSettings
from .game_logic import BLACK, EMPTY, WHITE, MoveHistory, winning_moves
from .local_match_bridge import decide_white_move, sequence_to_history
from .opening_book import (
    AntiBookEntry,
    BookEntry,
    code_to_move,
    history_to_sequence,
    load_anti_book_entries,
    load_book_entries,
    load_counter_book_entries,
    move_to_code,
)


class MatchEvalEngine(Protocol):
    def analyze(
        self,
        board: np.ndarray,
        own_color: int,
        settings: EngineSettings,
        timeout_ms: int,
        move_history: MoveHistory | None = None,
        time_left_ms: int | None = None,
    ) -> EngineAnalysis:
        ...


@dataclass(frozen=True)
class MatchEvalJob:
    id: str
    source: str
    prefix: str
    max_plies: int
    timeout_ms: int


@dataclass(frozen=True)
class MatchEvalStep:
    ply: int
    color: int
    move: str
    source: str
    reason: str
    eval_text: str | None
    depth: str | None
    pv: list[str]


@dataclass(frozen=True)
class MatchEvalResult:
    job_id: str
    source: str
    initial_prefix: str
    final_sequence: str
    stop_reason: str
    steps: list[MatchEvalStep]


def run_match_eval_job(
    job: MatchEvalJob,
    engine: MatchEvalEngine,
    book_entries: Iterable[BookEntry],
    anti_entries: Iterable[AntiBookEntry],
    settings: EngineSettings,
) -> MatchEvalResult:
    books = list(book_entries)
    anti_books = list(anti_entries)
    history = sequence_to_history(job.prefix)
    initial_prefix = history_to_sequence(history)
    steps: list[MatchEvalStep] = []
    stop_reason = "max_plies"

    while len(history) < job.max_plies:
        own_color = BLACK if len(history) % 2 == 0 else WHITE
        board = build_board(history)

        if own_color == WHITE:
            step = _decide_white_step(
                history=history,
                engine=engine,
                book_entries=books,
                anti_entries=anti_books,
                settings=settings,
                timeout_ms=job.timeout_ms,
            )
        else:
            step = _decide_black_step(
                history=history,
                board=board,
                engine=engine,
                settings=settings,
                timeout_ms=job.timeout_ms,
            )

        if step is None:
            stop_reason = "no_move"
            break
        move = code_to_move(step.move)
        if not _is_valid_empty_move(board, move):
            stop_reason = "invalid_move"
            break

        move_wins = move in winning_moves(board, own_color)
        history = [*history, (move[0], move[1], own_color)]
        steps.append(step)
        if move_wins:
            stop_reason = "black_win" if own_color == BLACK else "white_win"
            break
        if _is_forced_mate_eval(step.eval_text):
            stop_reason = "forced_mate"
            break
        if _is_forced_loss_eval(step.eval_text):
            stop_reason = "forced_loss"
            break

    return MatchEvalResult(
        job_id=job.id,
        source=job.source,
        initial_prefix=initial_prefix,
        final_sequence=history_to_sequence(history),
        stop_reason=stop_reason,
        steps=steps,
    )


def load_default_match_eval_books(base_dir: str | Path = ".") -> tuple[list[BookEntry], list[AntiBookEntry]]:
    base = Path(base_dir)
    book_dir = base / "data" / "books"
    entries = [
        *_tag_book_entries(load_book_entries(book_dir / "main_book.jsonl"), "main_book"),
        *_tag_book_entries(load_counter_book_entries(book_dir / "counter_book.jsonl"), "counter_book"),
        *_tag_book_entries(load_counter_book_entries(book_dir / "white_offbeat_book.jsonl"), "white_offbeat"),
        *_tag_book_entries(
            load_counter_book_entries(book_dir / "white_surprise_book_pending.jsonl"),
            "white_surprise_pending",
        ),
        *_tag_book_entries(
            load_counter_book_entries(book_dir / "white_surprise_book_mined_pending.jsonl"),
            "white_surprise_mined_pending",
        ),
    ]
    return entries, load_anti_book_entries(book_dir / "anti_book.jsonl")


def write_match_eval_results(path: str | Path, results: Iterable[MatchEvalResult]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as file:
        for result in results:
            file.write(json.dumps(_result_to_json(result), ensure_ascii=False, separators=(",", ":")) + "\n")


def write_match_eval_report(path: str | Path, results: Iterable[MatchEvalResult]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(format_match_eval_report(results), encoding="utf-8")


def summarize_match_eval_results(results: Iterable[MatchEvalResult]) -> dict:
    rows = list(results)
    all_steps = [step for result in rows for step in result.steps]
    source_counts = Counter(step.source for step in all_steps)
    reason_counts = Counter(step.reason for step in all_steps)
    stop_counts = Counter(result.stop_reason for result in rows)
    book_hits = sum(count for source, count in source_counts.items() if source.startswith("opening_book:"))
    offbeat_hits = sum(count for source, count in source_counts.items() if "white_offbeat" in source)
    counter_hits = sum(
        count
        for source, count in source_counts.items()
        if "counter_book" in source or "selfplay" in source
    )

    return {
        "total_games": len(rows),
        "total_steps": len(all_steps),
        "average_steps": round(len(all_steps) / len(rows), 2) if rows else 0,
        "book_hits": book_hits,
        "counter_book_hits": counter_hits,
        "white_offbeat_hits": offbeat_hits,
        "anti_book_blocked": reason_counts.get("anti_book_blocked_engine", 0),
        "engine_fallbacks": reason_counts.get("engine_fallback", 0),
        "tactical_fallbacks": reason_counts.get("local_tactical_fallback", 0),
        "source_counts": dict(source_counts),
        "reason_counts": dict(reason_counts),
        "stop_reason_counts": dict(stop_counts),
    }


def format_match_eval_report(results: Iterable[MatchEvalResult]) -> str:
    rows = list(results)
    summary = summarize_match_eval_results(rows)
    lines = ["# Match Eval Summary", ""]
    lines.append(f"Total games: {summary['total_games']}")
    lines.append(f"Total steps: {summary['total_steps']}")
    lines.append(f"Average steps: {summary['average_steps']}")
    lines.append(f"Book hits: {summary['book_hits']}")
    lines.append(f"Counter-book hits: {summary['counter_book_hits']}")
    lines.append(f"White offbeat hits: {summary['white_offbeat_hits']}")
    lines.append(f"Anti-book blocked: {summary['anti_book_blocked']}")
    lines.append(f"Engine fallbacks: {summary['engine_fallbacks']}")
    lines.append(f"Tactical fallbacks: {summary['tactical_fallbacks']}")
    lines.append("")
    lines.append("## Stop Reasons")
    lines.append("")
    for reason, count in sorted(summary["stop_reason_counts"].items()):
        lines.append(f"- {reason}: {count}")
    lines.append("")
    lines.append("## Source Counts")
    lines.append("")
    for source, count in sorted(summary["source_counts"].items()):
        lines.append(f"- {source}: {count}")
    lines.append("")
    lines.append("## Reason Counts")
    lines.append("")
    for reason, count in sorted(summary["reason_counts"].items()):
        lines.append(f"- {reason}: {count}")
    lines.append("")
    lines.append("## Games")
    lines.append("")
    lines.append("| Job | Source | Stop | Initial | Final | Steps | Last Source | Last Eval |")
    lines.append("| --- | --- | --- | --- | --- | ---: | --- | --- |")
    for result in rows:
        last_step = result.steps[-1] if result.steps else None
        lines.append(
            "| "
            + " | ".join(
                [
                    result.job_id,
                    result.source,
                    result.stop_reason,
                    result.initial_prefix,
                    result.final_sequence,
                    str(len(result.steps)),
                    last_step.source if last_step is not None else "",
                    last_step.eval_text if last_step is not None and last_step.eval_text is not None else "",
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Metric Keys")
    lines.append("")
    for key in (
        "book_hits",
        "counter_book_hits",
        "white_offbeat_hits",
        "anti_book_blocked",
        "engine_fallbacks",
        "tactical_fallbacks",
    ):
        lines.append(f"- {key}: {summary[key]}")
    return "\n".join(lines) + "\n"


def _decide_white_step(
    history: MoveHistory,
    engine: MatchEvalEngine,
    book_entries: list[BookEntry],
    anti_entries: list[AntiBookEntry],
    settings: EngineSettings,
    timeout_ms: int,
) -> MatchEvalStep | None:
    sequence = history_to_sequence(history)
    tracking_engine = _TrackingEngine(engine)
    decision = decide_white_move(
        sequence,
        engine=tracking_engine,
        book_entries=book_entries,
        anti_entries=anti_entries,
        settings=settings,
        timeout_ms=timeout_ms,
    )
    if decision.move is None:
        return None
    return MatchEvalStep(
        ply=len(history) + 1,
        color=WHITE,
        move=decision.move,
        source=decision.source,
        reason=decision.reason,
        eval_text=latest_eval_text(tracking_engine.last_analysis),
        depth=_latest_depth(tracking_engine.last_analysis),
        pv=_latest_pv(tracking_engine.last_analysis),
    )


def _decide_black_step(
    history: MoveHistory,
    board: np.ndarray,
    engine: MatchEvalEngine,
    settings: EngineSettings,
    timeout_ms: int,
) -> MatchEvalStep | None:
    analysis = engine.analyze(
        board,
        own_color=BLACK,
        settings=settings,
        timeout_ms=timeout_ms,
        move_history=history,
        time_left_ms=max(timeout_ms + 1000, MATCH_BUDGET_MS),
    )
    if analysis.move is None:
        return None
    return _analysis_to_step(
        ply=len(history) + 1,
        color=BLACK,
        move=analysis.move,
        source="rapfi",
        reason="black_engine",
        analysis=analysis,
    )


def _analysis_to_step(
    ply: int,
    color: int,
    move: tuple[int, int],
    source: str,
    reason: str,
    analysis: EngineAnalysis,
) -> MatchEvalStep:
    line = analysis.lines[0] if analysis.lines else None
    return MatchEvalStep(
        ply=ply,
        color=color,
        move=move_to_code(move),
        source=source,
        reason=reason,
        eval_text=latest_eval_text(analysis),
        depth=line.depth if line is not None else None,
        pv=[move_to_code(pv_move) for pv_move in (line.pv if line is not None else [])],
    )


def _tag_book_entries(entries: Iterable[BookEntry], label: str) -> list[BookEntry]:
    return [replace(entry, source=f"{label}:{entry.source}") for entry in entries]


class _TrackingEngine:
    def __init__(self, engine: MatchEvalEngine):
        self.engine = engine
        self.last_analysis: EngineAnalysis | None = None

    def analyze(
        self,
        board: np.ndarray,
        own_color: int,
        settings: EngineSettings,
        timeout_ms: int,
        move_history: MoveHistory | None = None,
        time_left_ms: int | None = None,
    ) -> EngineAnalysis:
        analysis = self.engine.analyze(
            board,
            own_color=own_color,
            settings=settings,
            timeout_ms=timeout_ms,
            move_history=move_history,
            time_left_ms=time_left_ms,
        )
        self.last_analysis = analysis
        return analysis


def _latest_depth(analysis: EngineAnalysis | None) -> str | None:
    if analysis is None or not analysis.lines:
        return None
    return analysis.lines[0].depth


def _latest_pv(analysis: EngineAnalysis | None) -> list[str]:
    if analysis is None or not analysis.lines:
        return []
    return [move_to_code(move) for move in analysis.lines[0].pv]


def _is_valid_empty_move(board: np.ndarray, move: tuple[int, int]) -> bool:
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == EMPTY


def _is_forced_mate_eval(eval_text: str | None) -> bool:
    return eval_text is not None and eval_text.strip().upper().startswith("+M")


def _is_forced_loss_eval(eval_text: str | None) -> bool:
    return eval_text is not None and eval_text.strip().upper().startswith("-M")


def _result_to_json(result: MatchEvalResult) -> dict:
    return {
        "job_id": result.job_id,
        "source": result.source,
        "initial_prefix": result.initial_prefix,
        "final_sequence": result.final_sequence,
        "stop_reason": result.stop_reason,
        "steps": [
            {
                "ply": step.ply,
                "color": "black" if step.color == BLACK else "white",
                "move": step.move,
                "source": step.source,
                "reason": step.reason,
                "eval": step.eval_text,
                "depth": step.depth,
                "pv": step.pv,
            }
            for step in result.steps
        ],
    }
