import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from .counterbook import build_board, latest_eval_text, parse_gomocalc_moves
from .engine import MATCH_BUDGET_MS, EngineAnalysis, EngineSettings
from .game_logic import BLACK, EMPTY, WHITE, MoveHistory, winning_moves
from .opening_candidates import OpeningCandidate
from .opening_book import BookEntry, code_to_move, history_to_sequence, move_to_code


class SelfPlayEngine(Protocol):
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
class SelfPlayJob:
    id: str
    source: str
    prefix: str
    max_plies: int
    timeout_ms: int


@dataclass(frozen=True)
class SelfPlayStep:
    ply: int
    color: int
    move: str
    eval_text: str | None
    depth: str | None
    pv: list[str]


@dataclass(frozen=True)
class SelfPlayResult:
    job_id: str
    source: str
    initial_prefix: str
    final_sequence: str
    stop_reason: str
    steps: list[SelfPlayStep]


def load_selfplay_jobs(path: str | Path) -> list[SelfPlayJob]:
    source = Path(path)
    jobs: list[SelfPlayJob] = []
    if not source.exists():
        return jobs

    with source.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            jobs.append(
                SelfPlayJob(
                    id=str(row["id"]),
                    source=str(row.get("source", "")),
                    prefix=str(row["prefix"]).strip().lower(),
                    max_plies=int(row.get("max_plies", 40)),
                    timeout_ms=int(row.get("timeout_ms", 3000)),
                )
            )
    return jobs


def write_selfplay_results(path: str | Path, results: Iterable[SelfPlayResult]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as file:
        for result in results:
            file.write(json.dumps(_result_to_json(result), ensure_ascii=False, separators=(",", ":")) + "\n")


def run_selfplay_job(
    job: SelfPlayJob,
    engine: SelfPlayEngine,
    settings: EngineSettings,
) -> SelfPlayResult:
    history = parse_gomocalc_moves(job.prefix)
    initial_prefix = history_to_sequence(history)
    steps: list[SelfPlayStep] = []
    stop_reason = "max_plies"

    while len(history) < job.max_plies:
        own_color = BLACK if len(history) % 2 == 0 else WHITE
        board = build_board(history)
        analysis = engine.analyze(
            board,
            own_color=own_color,
            settings=settings,
            timeout_ms=job.timeout_ms,
            move_history=history,
            time_left_ms=max(job.timeout_ms + 1000, MATCH_BUDGET_MS),
        )
        move = analysis.move
        if move is None:
            stop_reason = "no_move"
            break
        if not _is_valid_empty_move(board, move):
            stop_reason = "invalid_move"
            break

        move_wins = move in winning_moves(board, own_color)
        history = [*history, (move[0], move[1], own_color)]
        step = _analysis_to_step(len(history), own_color, move, analysis)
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

    return SelfPlayResult(
        job_id=job.id,
        source=job.source,
        initial_prefix=initial_prefix,
        final_sequence=history_to_sequence(history),
        stop_reason=stop_reason,
        steps=steps,
    )


def jobs_from_book_entries(
    entries: Iterable[BookEntry],
    max_plies: int,
    timeout_ms: int,
) -> list[SelfPlayJob]:
    jobs: list[SelfPlayJob] = []
    for entry in entries:
        if not entry.verified or entry.color != WHITE:
            continue
        prefix = entry.sequence + entry.next
        jobs.append(
            SelfPlayJob(
                id=f"book-{entry.source}-{entry.sequence}-{entry.next}",
                source=entry.source,
                prefix=prefix,
                max_plies=max_plies,
                timeout_ms=timeout_ms,
            )
        )
    return jobs


def jobs_from_opening_candidates(
    candidates: Iterable[OpeningCandidate],
    max_plies: int,
    timeout_ms: int,
    verdicts: set[str] | None = None,
) -> list[SelfPlayJob]:
    jobs: list[SelfPlayJob] = []
    for candidate in candidates:
        if verdicts is not None and candidate.verdict not in verdicts:
            continue
        jobs.append(
            SelfPlayJob(
                id=f"candidate-{candidate.prefix_after_black5}",
                source=f"{candidate.source}:{candidate.verdict}",
                prefix=candidate.prefix_after_black5,
                max_plies=max_plies,
                timeout_ms=timeout_ms,
            )
        )
    return jobs


def format_selfplay_report(results: Iterable[SelfPlayResult]) -> str:
    rows = list(results)
    lines = ["# Selfplay Summary", ""]
    lines.append(f"Total jobs: {len(rows)}")
    lines.append("")
    lines.append("| Job | Source | Stop | Initial | Final | Steps | Last Eval |")
    lines.append("| --- | --- | --- | --- | --- | ---: | --- |")
    for result in rows:
        last_eval = result.steps[-1].eval_text if result.steps else ""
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
                    last_eval or "",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def write_selfplay_report(path: str | Path, results: Iterable[SelfPlayResult]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(format_selfplay_report(results), encoding="utf-8")


def _analysis_to_step(
    ply: int,
    color: int,
    move: tuple[int, int],
    analysis: EngineAnalysis,
) -> SelfPlayStep:
    line = analysis.lines[0] if analysis.lines else None
    return SelfPlayStep(
        ply=ply,
        color=color,
        move=move_to_code(move),
        eval_text=latest_eval_text(analysis),
        depth=line.depth if line is not None else None,
        pv=[move_to_code(pv_move) for pv_move in (line.pv if line is not None else [])],
    )


def _is_valid_empty_move(board: np.ndarray, move: tuple[int, int]) -> bool:
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == EMPTY


def _is_forced_mate_eval(eval_text: str | None) -> bool:
    return eval_text is not None and eval_text.strip().upper().startswith("+M")


def _is_forced_loss_eval(eval_text: str | None) -> bool:
    return eval_text is not None and eval_text.strip().upper().startswith("-M")


def _result_to_json(result: SelfPlayResult) -> dict:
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
                "eval": step.eval_text,
                "depth": step.depth,
                "pv": step.pv,
            }
            for step in result.steps
        ],
    }
