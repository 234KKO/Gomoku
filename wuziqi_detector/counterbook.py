import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .engine import (
    EngineLine,
    MATCH_BUDGET_MS,
    EngineAnalysis,
    EngineSettings,
    PersistentGomocupEngine,
    apply_engine_settings_to_config_file,
    discover_engine_path,
)
from .game_logic import BLACK, EMPTY, WHITE, MoveHistory, winning_moves


class AnalysisEngine(Protocol):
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
class CandidateCheck:
    move: tuple[int, int]
    safe: bool
    opponent_move: tuple[int, int] | None
    opponent_eval: str | None
    forced_mate_distance: int | None
    analysis: EngineAnalysis


@dataclass(frozen=True)
class PlyScan:
    ply: int
    prefix: MoveHistory
    actual_move: tuple[int, int] | None
    checks: list[CandidateCheck]


def parse_gomocalc_moves(source: str, board_size: int = 15) -> MoveHistory:
    fragment = source.rsplit("#/", 1)[-1]
    tokens = re.findall(r"[a-oA-O](?:1[0-5]|[1-9])", fragment)
    history: MoveHistory = []
    for index, token in enumerate(tokens):
        col = ord(token[0].lower()) - ord("a")
        row = board_size - int(token[1:])
        if not (0 <= row < board_size and 0 <= col < board_size):
            continue
        stone = BLACK if index % 2 == 0 else WHITE
        history.append((row, col, stone))
    return history


def build_board(history: MoveHistory, board_size: int = 15) -> np.ndarray:
    board = np.zeros((board_size, board_size), dtype=np.uint8)
    for row, col, stone in history:
        if 0 <= row < board_size and 0 <= col < board_size:
            board[row, col] = stone
    return board


def candidate_moves(
    board: np.ndarray,
    analysis: EngineAnalysis | None = None,
    actual_move: tuple[int, int] | None = None,
    extra_candidates: list[tuple[int, int]] | None = None,
    max_candidates: int = 16,
    radius: int = 2,
) -> list[tuple[int, int]]:
    ordered: list[tuple[int, int]] = []

    if analysis is not None:
        _append_candidate(ordered, board, analysis.move)
        for move in analysis.candidates:
            _append_candidate(ordered, board, move)

    for move in extra_candidates or []:
        _append_candidate(ordered, board, move)

    _append_candidate(ordered, board, actual_move)

    for move in _nearby_empty_moves(board, radius=radius):
        _append_candidate(ordered, board, move)
        if len(ordered) >= max_candidates:
            break

    return ordered[:max_candidates]


def check_white_candidate(
    board: np.ndarray,
    prefix: MoveHistory,
    move: tuple[int, int],
    engine: AnalysisEngine,
    settings: EngineSettings,
    black_timeout_ms: int = 7000,
) -> CandidateCheck:
    simulated = board.copy()
    simulated[move] = WHITE
    simulated_history = [*prefix, (move[0], move[1], WHITE)]
    immediate_wins = winning_moves(simulated, BLACK)
    if immediate_wins:
        analysis = EngineAnalysis(
            move=immediate_wins[0],
            lines=[EngineLine(depth="local", eval_text="+M1", pv=[immediate_wins[0]])],
            candidates=immediate_wins,
            raw_output="local tactical immediate black win",
        )
        return CandidateCheck(
            move=move,
            safe=False,
            opponent_move=immediate_wins[0],
            opponent_eval="+M1",
            forced_mate_distance=1,
            analysis=analysis,
        )
    analysis = engine.analyze(
        simulated,
        own_color=BLACK,
        settings=settings,
        timeout_ms=black_timeout_ms,
        move_history=simulated_history,
        time_left_ms=max(black_timeout_ms + 1000, MATCH_BUDGET_MS),
    )
    distance = forced_mate_distance(analysis)
    return CandidateCheck(
        move=move,
        safe=distance is None,
        opponent_move=analysis.move,
        opponent_eval=latest_eval_text(analysis),
        forced_mate_distance=distance,
        analysis=analysis,
    )


def scan_counterbook(
    history: MoveHistory,
    engine: AnalysisEngine,
    settings: EngineSettings,
    start_ply: int | None = None,
    end_ply: int | None = None,
    max_candidates: int = 12,
    white_timeout_ms: int = 3000,
    black_timeout_ms: int = 7000,
    extra_candidates_provider: Callable[[MoveHistory], list[tuple[int, int]]] | None = None,
) -> list[PlyScan]:
    if start_ply is None:
        start_ply = 2
    if end_ply is None:
        end_ply = len(history) if len(history) % 2 == 0 else len(history) - 1

    results: list[PlyScan] = []
    for ply in range(start_ply, end_ply + 1):
        if ply % 2 != 0 or not (1 <= ply <= len(history)):
            continue
        actual_row, actual_col, actual_stone = history[ply - 1]
        if actual_stone != WHITE:
            continue

        prefix = list(history[: ply - 1])
        board = build_board(prefix)
        white_analysis = engine.analyze(
            board,
            own_color=WHITE,
            settings=settings,
            timeout_ms=white_timeout_ms,
            move_history=prefix,
            time_left_ms=max(white_timeout_ms + 1000, MATCH_BUDGET_MS),
        )
        checks: list[CandidateCheck] = []
        for move in candidate_moves(
            board,
            analysis=white_analysis,
            extra_candidates=extra_candidates_provider(prefix) if extra_candidates_provider else None,
            actual_move=(actual_row, actual_col),
            max_candidates=max_candidates,
        ):
            checks.append(
                check_white_candidate(
                    board,
                    prefix,
                    move,
                    engine,
                    settings,
                    black_timeout_ms=black_timeout_ms,
                )
            )
        results.append(PlyScan(ply=ply, prefix=prefix, actual_move=(actual_row, actual_col), checks=checks))
    return results


def renjunet_extra_candidates_provider(
    games,
    min_count: int = 1,
    max_candidates: int | None = None,
):
    from .renjunet import opening_candidates_from_games

    def provider(prefix: MoveHistory) -> list[tuple[int, int]]:
        return [
            move
            for move, _count in opening_candidates_from_games(
                games,
                prefix,
                min_count=min_count,
                max_candidates=max_candidates,
            )
        ]

    return provider


def load_renjunet_extra_candidates_provider(
    database_path: str | Path,
    min_count: int = 1,
    max_candidates: int | None = None,
    limit: int | None = None,
):
    from .renjunet import iter_renjunet_games

    games = iter_renjunet_games(database_path, limit=limit)
    return renjunet_extra_candidates_provider(
        games,
        min_count=min_count,
        max_candidates=max_candidates,
    )


def select_counterbook_move(scan: PlyScan) -> tuple[int, int] | None:
    safe_checks = [check for check in scan.checks if check.safe]
    if safe_checks:
        return min(safe_checks, key=lambda check: (_eval_sort_key(check.opponent_eval), check.move)).move

    losing_checks = [check for check in scan.checks if check.forced_mate_distance is not None]
    if losing_checks:
        return max(losing_checks, key=lambda check: (check.forced_mate_distance or 0, check.move)).move
    return scan.actual_move


def format_opening_book_entry(prefix: MoveHistory, move: tuple[int, int]) -> str:
    lines = ["    ("]
    for row, col, stone in prefix:
        color_name = "BLACK" if stone == BLACK else "WHITE"
        lines.append(f"        ({row}, {col}, {color_name}),")
    lines.append(f"    ): ({move[0]}, {move[1]}),")
    return "\n".join(lines)


def format_scan_report(scans: list[PlyScan]) -> str:
    lines: list[str] = []
    for scan in scans:
        selected = select_counterbook_move(scan)
        lines.append(f"PLY {scan.ply} actual={move_to_gomocalc(scan.actual_move)} selected={move_to_gomocalc(selected)}")
        for check in scan.checks:
            status = "SAFE" if check.safe else f"LOSE +M{check.forced_mate_distance}"
            lines.append(
                "  "
                f"{move_to_gomocalc(check.move):>3} {status:<10} "
                f"black={move_to_gomocalc(check.opponent_move)} eval={check.opponent_eval or ''}"
            )
        if selected is not None:
            lines.append(format_opening_book_entry(scan.prefix, selected))
        lines.append("")
    return "\n".join(lines).rstrip()


def move_to_gomocalc(move: tuple[int, int] | None, board_size: int = 15) -> str:
    if move is None:
        return "-"
    row, col = move
    return f"{chr(ord('A') + col)}{board_size - row}"


def latest_eval_text(analysis: EngineAnalysis | None) -> str | None:
    if analysis is None or not analysis.lines:
        return None
    return analysis.lines[0].eval_text


def forced_mate_distance(analysis: EngineAnalysis | None) -> int | None:
    eval_text = latest_eval_text(analysis)
    if eval_text is None:
        return None
    text = eval_text.strip().upper()
    if not text.startswith("+M"):
        return None
    distance = text[2:]
    return int(distance) if distance.isdigit() else 0


def _append_candidate(
    ordered: list[tuple[int, int]],
    board: np.ndarray,
    move: tuple[int, int] | None,
) -> None:
    if move is None or move in ordered:
        return
    row, col = move
    if 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == EMPTY:
        ordered.append(move)


def _nearby_empty_moves(board: np.ndarray, radius: int) -> list[tuple[int, int]]:
    occupied = np.argwhere(board != EMPTY)
    if occupied.size == 0:
        return [(board.shape[0] // 2, board.shape[1] // 2)]

    moves: set[tuple[int, int]] = set()
    for row, col in occupied:
        for row_delta in range(-radius, radius + 1):
            for col_delta in range(-radius, radius + 1):
                next_row = int(row) + row_delta
                next_col = int(col) + col_delta
                if 0 <= next_row < board.shape[0] and 0 <= next_col < board.shape[1]:
                    if board[next_row, next_col] == EMPTY:
                        moves.add((next_row, next_col))

    center = (board.shape[0] // 2, board.shape[1] // 2)
    return sorted(
        moves,
        key=lambda move: (
            (move[0] - center[0]) ** 2 + (move[1] - center[1]) ** 2,
            move[0] * board.shape[1] + move[1],
        ),
    )


def _eval_sort_key(eval_text: str | None) -> int:
    if eval_text is None:
        return 0
    text = eval_text.strip().upper()
    if text.startswith("+M"):
        distance = text[2:]
        return 1_000_000 - (int(distance) if distance.isdigit() else 0)
    if text.startswith("-M"):
        distance = text[2:]
        return -1_000_000 + (int(distance) if distance.isdigit() else 0)
    try:
        return int(float(text))
    except ValueError:
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan white counter-book candidates against a Gomocup engine.")
    parser.add_argument("source", help="Gomocalc URL or compact move string.")
    parser.add_argument("--engine", default=None, help="Path to Gomocup/Rapfi executable.")
    parser.add_argument("--start-ply", type=int, default=2, help="First 1-based ply to scan.")
    parser.add_argument("--end-ply", type=int, default=None, help="Last 1-based ply to scan.")
    parser.add_argument("--max-candidates", type=int, default=10, help="Candidates per white ply.")
    parser.add_argument("--white-timeout-ms", type=int, default=3000)
    parser.add_argument("--black-timeout-ms", type=int, default=7000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hash-mb", type=int, default=128)
    parser.add_argument("--candidate-range", default="square3_line4")
    parser.add_argument("--renjunet-db", default=None, help="Local RenjuNet XML or XML.GZ database.")
    parser.add_argument(
        "--download-renjunet",
        action="store_true",
        help="Download RenjuNet game database before scanning.",
    )
    parser.add_argument(
        "--renjunet-output",
        default="data/renjunet-games.xml.gz",
        help="Where --download-renjunet stores the database.",
    )
    parser.add_argument("--renjunet-min-count", type=int, default=1)
    parser.add_argument("--renjunet-max-candidates", type=int, default=8)
    parser.add_argument("--renjunet-limit", type=int, default=None, help="Limit games loaded from the database.")
    args = parser.parse_args(argv)

    engine_path = Path(args.engine) if args.engine else discover_engine_path(".")
    if engine_path is None:
        raise SystemExit("No engine executable found. Use --engine PATH.")

    settings = EngineSettings(
        thread_num=args.threads,
        hash_mb=args.hash_mb,
        candidate_range=args.candidate_range,
    )
    apply_engine_settings_to_config_file(engine_path, settings)

    extra_candidates_provider = None
    renjunet_db = Path(args.renjunet_db) if args.renjunet_db else None
    if args.download_renjunet:
        from .renjunet import download_renjunet_database

        renjunet_db = download_renjunet_database(args.renjunet_output)
    if renjunet_db is not None:
        extra_candidates_provider = load_renjunet_extra_candidates_provider(
            renjunet_db,
            min_count=args.renjunet_min_count,
            max_candidates=args.renjunet_max_candidates,
            limit=args.renjunet_limit,
        )

    history = parse_gomocalc_moves(args.source)
    engine = PersistentGomocupEngine(str(engine_path), settings=settings)
    try:
        scans = scan_counterbook(
            history,
            engine,
            settings,
            start_ply=args.start_ply,
            end_ply=args.end_ply,
            max_candidates=args.max_candidates,
            white_timeout_ms=args.white_timeout_ms,
            black_timeout_ms=args.black_timeout_ms,
            extra_candidates_provider=extra_candidates_provider,
        )
    finally:
        engine.close()

    print(format_scan_report(scans))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
