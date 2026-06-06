import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from .counterbook import (
    build_board,
    candidate_moves,
    check_white_candidate,
    forced_mate_distance,
    latest_eval_text,
    parse_gomocalc_moves,
)
from .engine import EngineAnalysis, EngineSettings
from .game_logic import BLACK, EMPTY, WHITE, MoveHistory
from .opening_book import code_to_move, move_to_code
from .opening_candidates import OpeningCandidate
from .renjunet import RenjuNetGame, opening_candidates_from_games


SURPRISE_CATEGORIES = {"safe", "poison", "longest_survival"}


class SurpriseEngine(Protocol):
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
class WhiteSurprisePrefix:
    id: str
    opening: str
    source: str
    prefix: str
    verdict: str


@dataclass(frozen=True)
class WhiteSurpriseCandidate:
    prefix: WhiteSurprisePrefix
    reply: str
    category: str
    popularity_count: int
    popularity_rank: int | None
    sources: tuple[str, ...]
    black_reply: str | None
    black_eval: str | None
    forced_mate_distance: int | None
    white_eval: int | None = 0
    top_eval: int | None = 0
    eval_gap: int = 0
    risk: str = "unknown"
    risk_eval: int | None = None
    surprise_score: int = 0
    complexity_score: int = 0
    final_score: int = 0

    @property
    def sequence_after_reply(self) -> str:
        return self.prefix.prefix + self.reply


@dataclass(frozen=True)
class WhiteSurpriseFilter:
    prefix: WhiteSurprisePrefix
    reply: str
    white_eval: int | None
    top_eval: int | None
    eval_gap: int
    risk: str
    risk_eval: int | None
    surprise_score: int
    complexity_score: int
    final_score: int

    @property
    def sequence_after_reply(self) -> str:
        return self.prefix.prefix + self.reply


def prefixes_from_opening_candidates(
    candidates: Iterable[OpeningCandidate],
    verdicts: set[str] | None = None,
) -> list[WhiteSurprisePrefix]:
    prefixes: list[WhiteSurprisePrefix] = []
    seen: set[str] = set()
    for candidate in candidates:
        if verdicts is not None and candidate.verdict not in verdicts:
            continue
        prefix = candidate.prefix_after_black5
        if prefix in seen:
            continue
        seen.add(prefix)
        prefixes.append(
            WhiteSurprisePrefix(
                id=_ascii_id(prefix),
                opening=candidate.opening,
                source=candidate.source,
                prefix=prefix,
                verdict=candidate.verdict,
            )
        )
    return prefixes


def generate_white_surprise_candidates(
    prefixes: Iterable[WhiteSurprisePrefix],
    engine: SurpriseEngine,
    settings: EngineSettings,
    games: Iterable[RenjuNetGame] = (),
    max_candidates: int = 12,
    low_popularity_max: int = 1,
    white_timeout_ms: int = 3000,
    black_timeout_ms: int = 7000,
    nearby_radius: int = 2,
    renjunet_min_count: int = 1,
    renjunet_high_candidates: int = 6,
    renjunet_low_candidates: int = 6,
) -> list[WhiteSurpriseCandidate]:
    game_rows = list(games)
    results: list[WhiteSurpriseCandidate] = []
    for prefix in prefixes:
        results.extend(
            scan_white_surprise_prefix(
                prefix,
                engine,
                settings,
                game_rows,
                max_candidates=max_candidates,
                low_popularity_max=low_popularity_max,
                white_timeout_ms=white_timeout_ms,
                black_timeout_ms=black_timeout_ms,
                nearby_radius=nearby_radius,
                renjunet_min_count=renjunet_min_count,
                renjunet_high_candidates=renjunet_high_candidates,
                renjunet_low_candidates=renjunet_low_candidates,
            )
        )
    return results


def scan_white_surprise_prefix(
    prefix: WhiteSurprisePrefix,
    engine: SurpriseEngine,
    settings: EngineSettings,
    games: Iterable[RenjuNetGame],
    max_candidates: int = 12,
    low_popularity_max: int = 1,
    white_timeout_ms: int = 3000,
    black_timeout_ms: int = 7000,
    nearby_radius: int = 2,
    renjunet_min_count: int = 1,
    renjunet_high_candidates: int = 6,
    renjunet_low_candidates: int = 6,
) -> list[WhiteSurpriseCandidate]:
    history = parse_gomocalc_moves(prefix.prefix)
    if len(history) % 2 != 1:
        raise ValueError(f"white surprise prefix must end after black move: {prefix.prefix!r}")

    board = build_board(history)
    white_analysis = engine.analyze(
        board,
        own_color=WHITE,
        settings=settings,
        timeout_ms=white_timeout_ms,
        move_history=history,
    )
    renjunet_candidates = opening_candidates_from_games(
        games,
        history,
        min_count=renjunet_min_count,
        max_candidates=None,
    )
    popularity_by_move = dict(renjunet_candidates)
    rank_by_move = {move: index + 1 for index, (move, _count) in enumerate(renjunet_candidates)}
    sources_by_move = _candidate_sources(
        board,
        white_analysis,
        renjunet_candidates,
        low_popularity_max=low_popularity_max,
        renjunet_high_candidates=renjunet_high_candidates,
        renjunet_low_candidates=renjunet_low_candidates,
        nearby_radius=nearby_radius,
    )
    ordered_moves = candidate_moves(
        board,
        analysis=white_analysis,
        extra_candidates=list(sources_by_move),
        max_candidates=max_candidates,
        radius=nearby_radius,
    )

    rows: list[WhiteSurpriseCandidate] = []
    for move in ordered_moves:
        check = check_white_candidate(
            board,
            history,
            move,
            engine,
            settings,
            black_timeout_ms=black_timeout_ms,
        )
        rows.append(
            WhiteSurpriseCandidate(
                prefix=prefix,
                reply=move_to_code(move),
                category="safe" if check.safe else "poison",
                popularity_count=popularity_by_move.get(move, 0),
                popularity_rank=rank_by_move.get(move),
                sources=tuple(sources_by_move.get(move, ["nearby"])),
                black_reply=move_to_code(check.opponent_move) if check.opponent_move is not None else None,
                black_eval=check.opponent_eval,
                forced_mate_distance=check.forced_mate_distance,
            )
        )

    if rows and not any(row.category == "safe" for row in rows):
        best = _longest_survival(rows)
        rows = [
            row if row is not best else _replace_category(row, "longest_survival")
            for row in rows
        ]
    return rows


def write_white_surprise_pending(
    path: str | Path,
    candidates: Iterable[WhiteSurpriseCandidate],
    max_popularity: int = 1,
    weight: int = 150,
    filters: Iterable[WhiteSurpriseFilter] = (),
) -> int:
    filter_by_key = {
        (item.prefix.prefix, item.reply): item
        for item in filters
    }
    rows = [
        _candidate_to_pending_row(
            candidate,
            weight=weight,
            filter_result=filter_by_key.get((candidate.prefix.prefix, candidate.reply)),
        )
        for candidate in candidates
        if _is_pending_candidate(
            candidate,
            filter_by_key.get((candidate.prefix.prefix, candidate.reply)),
            max_popularity=max_popularity,
        )
    ]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(rows)


def write_white_surprise_audit(
    path: str | Path,
    candidates: Iterable[WhiteSurpriseCandidate],
) -> int:
    rows = [_candidate_to_audit_row(candidate) for candidate in candidates]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(rows)


def evaluate_safe_candidate(
    prefix: WhiteSurprisePrefix,
    reply: str,
    engine: SurpriseEngine,
    settings: EngineSettings,
    popularity_count: int,
    popularity_rank: int | None,
    low_popularity_max: int = 1,
    risk_timeout_ms: int = 7000,
) -> WhiteSurpriseFilter:
    history = parse_gomocalc_moves(prefix.prefix)
    board = build_board(history)
    reply_move = code_to_move(reply)
    _ensure_empty(board, reply_move, prefix.prefix)

    top_analysis = engine.analyze(
        board,
        own_color=WHITE,
        settings=settings,
        timeout_ms=risk_timeout_ms,
        move_history=history,
    )
    top_eval = _eval_score(latest_eval_text(top_analysis))

    after_reply = board.copy()
    after_reply[reply_move] = WHITE
    history_after_reply = [*history, (reply_move[0], reply_move[1], WHITE)]
    black_analysis = engine.analyze(
        after_reply,
        own_color=BLACK,
        settings=settings,
        timeout_ms=risk_timeout_ms,
        move_history=history_after_reply,
    )
    if forced_mate_distance(black_analysis) is not None:
        return _filter_result(
            prefix,
            reply,
            top_eval=top_eval,
            white_eval=-1_000_000,
            risk="black_forced_mate",
            risk_eval=None,
            popularity_count=popularity_count,
            popularity_rank=popularity_rank,
            low_popularity_max=low_popularity_max,
            complexity_score=_complexity_score(black_analysis, None),
        )

    black_reply = black_analysis.move
    if black_reply is None or not _is_empty(after_reply, black_reply):
        return _filter_result(
            prefix,
            reply,
            top_eval=top_eval,
            white_eval=top_eval,
            risk="no_black_reply",
            risk_eval=top_eval,
            popularity_count=popularity_count,
            popularity_rank=popularity_rank,
            low_popularity_max=low_popularity_max,
            complexity_score=_complexity_score(black_analysis, None),
        )

    after_black = after_reply.copy()
    after_black[black_reply] = BLACK
    history_after_black = [*history_after_reply, (black_reply[0], black_reply[1], BLACK)]
    white_followup = engine.analyze(
        after_black,
        own_color=WHITE,
        settings=settings,
        timeout_ms=risk_timeout_ms,
        move_history=history_after_black,
    )
    followup_eval_text = latest_eval_text(white_followup)
    white_eval = _eval_score(followup_eval_text)
    if _is_forced_loss_eval(followup_eval_text):
        return _filter_result(
            prefix,
            reply,
            top_eval=top_eval,
            white_eval=white_eval,
            risk="two_step_forced_loss",
            risk_eval=None,
            popularity_count=popularity_count,
            popularity_rank=popularity_rank,
            low_popularity_max=low_popularity_max,
            complexity_score=_complexity_score(black_analysis, white_followup),
        )

    risk = "white_forced_mate" if _is_forced_mate_eval(followup_eval_text) else "safe"
    return _filter_result(
        prefix,
        reply,
        top_eval=top_eval,
        white_eval=white_eval,
        risk=risk,
        risk_eval=white_eval if risk == "safe" else None,
        popularity_count=popularity_count,
        popularity_rank=popularity_rank,
        low_popularity_max=low_popularity_max,
        complexity_score=_complexity_score(black_analysis, white_followup),
    )


def evaluate_white_surprise_filters(
    candidates: Iterable[WhiteSurpriseCandidate],
    engine: SurpriseEngine,
    settings: EngineSettings,
    low_popularity_max: int = 1,
    risk_timeout_ms: int = 7000,
) -> list[WhiteSurpriseFilter]:
    results: list[WhiteSurpriseFilter] = []
    for candidate in candidates:
        if candidate.category != "safe" or candidate.popularity_count > low_popularity_max:
            continue
        results.append(
            evaluate_safe_candidate(
                candidate.prefix,
                candidate.reply,
                engine,
                settings,
                popularity_count=candidate.popularity_count,
                popularity_rank=candidate.popularity_rank,
                low_popularity_max=low_popularity_max,
                risk_timeout_ms=risk_timeout_ms,
            )
        )
    return results


def make_white_surprise_confirm_jobs(
    filters: Iterable[WhiteSurpriseFilter],
    max_eval_gap: int = 80,
    min_final_score: int = 0,
    max_plies: int = 36,
    timeout_ms: int = 3000,
) -> list[dict]:
    jobs: list[dict] = []
    accepted = [
        item
        for item in filters
        if item.risk in {"safe", "white_forced_mate", "no_black_reply"}
        and item.eval_gap <= max_eval_gap
        and item.final_score >= min_final_score
    ]
    accepted.sort(key=lambda item: (-item.final_score, item.eval_gap, item.sequence_after_reply))
    for item in accepted:
        jobs.append(
            {
                "id": f"confirm-white-surprise-{_ascii_id(item.prefix.prefix)}-{_ascii_id(item.reply)}",
                "source": (
                    f"white_surprise:{item.prefix.source}:"
                    f"score_{item.final_score}_gap_{item.eval_gap}"
                ),
                "prefix": item.sequence_after_reply,
                "max_plies": max_plies,
                "timeout_ms": timeout_ms,
            }
        )
    return jobs


def write_white_surprise_confirm_jobs(path: str | Path, jobs: Iterable[dict]) -> int:
    rows = list(jobs)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(rows)


def candidate_summary(candidates: Iterable[WhiteSurpriseCandidate]) -> dict[str, int]:
    counter = Counter(candidate.category for candidate in candidates)
    return {category: counter.get(category, 0) for category in sorted(SURPRISE_CATEGORIES)}


def _candidate_sources(
    board: np.ndarray,
    white_analysis: EngineAnalysis,
    renjunet_candidates: list[tuple[tuple[int, int], int]],
    low_popularity_max: int,
    renjunet_high_candidates: int,
    renjunet_low_candidates: int,
    nearby_radius: int,
) -> dict[tuple[int, int], list[str]]:
    sources: defaultdict[tuple[int, int], list[str]] = defaultdict(list)

    _add_source(sources, board, white_analysis.move, "rapfi_best")
    for move in white_analysis.candidates:
        _add_source(sources, board, move, "rapfi_candidate")

    high_popularity = [
        move
        for move, count in renjunet_candidates
        if count > low_popularity_max
    ][: max(0, renjunet_high_candidates)]
    for move in high_popularity:
        _add_source(sources, board, move, "renjunet_high")

    low_popularity = [
        move
        for move, count in renjunet_candidates
        if count <= low_popularity_max
    ][: max(0, renjunet_low_candidates)]
    for move in low_popularity:
        _add_source(sources, board, move, "renjunet_low")

    for move in _nearby_tactical_moves(board, radius=nearby_radius):
        if move not in sources:
            _add_source(sources, board, move, "nearby")

    return dict(sources)


def _nearby_tactical_moves(board: np.ndarray, radius: int) -> list[tuple[int, int]]:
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
            _line_neighbor_score(board, move),
            (move[0] - center[0]) ** 2 + (move[1] - center[1]) ** 2,
            move_to_code(move),
        ),
    )


def _line_neighbor_score(board: np.ndarray, move: tuple[int, int]) -> int:
    row, col = move
    score = 0
    for row_delta, col_delta in ((1, 0), (0, 1), (1, 1), (1, -1)):
        friendly = 0
        enemy = 0
        for direction in (-1, 1):
            for distance in range(1, 5):
                next_row = row + row_delta * distance * direction
                next_col = col + col_delta * distance * direction
                if not (0 <= next_row < board.shape[0] and 0 <= next_col < board.shape[1]):
                    break
                stone = board[next_row, next_col]
                if stone == EMPTY:
                    break
                if stone == WHITE:
                    friendly += 1
                elif stone == BLACK:
                    enemy += 1
        score = max(score, friendly * 3 + enemy * 2)
    return -score


def _add_source(
    sources: defaultdict[tuple[int, int], list[str]],
    board: np.ndarray,
    move: tuple[int, int] | None,
    source: str,
) -> None:
    if move is None:
        return
    row, col = move
    if not (0 <= row < board.shape[0] and 0 <= col < board.shape[1]):
        return
    if board[row, col] != EMPTY:
        return
    if source not in sources[move]:
        sources[move].append(source)


def _longest_survival(candidates: list[WhiteSurpriseCandidate]) -> WhiteSurpriseCandidate:
    return max(
        candidates,
        key=lambda candidate: (
            candidate.forced_mate_distance or -1,
            -candidate.popularity_count,
            candidate.reply,
        ),
    )


def _replace_category(
    candidate: WhiteSurpriseCandidate,
    category: str,
) -> WhiteSurpriseCandidate:
    return WhiteSurpriseCandidate(
        prefix=candidate.prefix,
        reply=candidate.reply,
        category=category,
        popularity_count=candidate.popularity_count,
        popularity_rank=candidate.popularity_rank,
        sources=candidate.sources,
        black_reply=candidate.black_reply,
        black_eval=candidate.black_eval,
        forced_mate_distance=candidate.forced_mate_distance,
        white_eval=candidate.white_eval,
        top_eval=candidate.top_eval,
        eval_gap=candidate.eval_gap,
        risk=candidate.risk,
        risk_eval=candidate.risk_eval,
        surprise_score=candidate.surprise_score,
        complexity_score=candidate.complexity_score,
        final_score=candidate.final_score,
    )


def _candidate_to_pending_row(
    candidate: WhiteSurpriseCandidate,
    weight: int,
    filter_result: WhiteSurpriseFilter | None = None,
) -> dict:
    white_eval = filter_result.white_eval if filter_result is not None else candidate.white_eval
    top_eval = filter_result.top_eval if filter_result is not None else candidate.top_eval
    eval_gap = filter_result.eval_gap if filter_result is not None else candidate.eval_gap
    risk = filter_result.risk if filter_result is not None else candidate.risk
    risk_eval = filter_result.risk_eval if filter_result is not None else candidate.risk_eval
    surprise_score = (
        filter_result.surprise_score if filter_result is not None else candidate.surprise_score
    )
    complexity_score = (
        filter_result.complexity_score if filter_result is not None else candidate.complexity_score
    )
    final_score = filter_result.final_score if filter_result is not None else candidate.final_score
    return {
        "prefix": candidate.prefix.prefix,
        "reply": candidate.reply,
        "color": "white",
        "weight": weight,
        "source": f"white_surprise:{candidate.prefix.opening}:{candidate.prefix.source}",
        "verified": False,
        "category": candidate.category,
        "popularity_count": candidate.popularity_count,
        "popularity_rank": candidate.popularity_rank,
        "candidate_sources": list(candidate.sources),
        "white_eval": white_eval,
        "top_eval": top_eval,
        "eval_gap": eval_gap,
        "risk": risk,
        "risk_eval": risk_eval,
        "surprise_score": surprise_score,
        "complexity_score": complexity_score,
        "final_score": final_score,
        "black_reply": candidate.black_reply,
        "black_eval": candidate.black_eval,
        "forced_mate_distance": candidate.forced_mate_distance,
        "opening": candidate.prefix.opening,
        "opening_verdict": candidate.prefix.verdict,
    }


def _is_pending_candidate(
    candidate: WhiteSurpriseCandidate,
    filter_result: WhiteSurpriseFilter | None,
    max_popularity: int,
) -> bool:
    if candidate.category != "safe" or candidate.popularity_count > max_popularity:
        return False
    if filter_result is None:
        return True
    return filter_result.risk in {"safe", "white_forced_mate", "no_black_reply"}


def _candidate_to_audit_row(candidate: WhiteSurpriseCandidate) -> dict:
    return {
        **_candidate_to_pending_row(candidate, weight=0),
        "sequence_after_reply": candidate.sequence_after_reply,
    }


def _filter_result(
    prefix: WhiteSurprisePrefix,
    reply: str,
    top_eval: int | None,
    white_eval: int | None,
    risk: str,
    risk_eval: int | None,
    popularity_count: int,
    popularity_rank: int | None,
    low_popularity_max: int,
    complexity_score: int,
) -> WhiteSurpriseFilter:
    eval_gap = _eval_gap(top_eval, white_eval)
    surprise_score = _surprise_score(popularity_count, popularity_rank, low_popularity_max)
    risk_penalty = _risk_penalty(risk)
    final_score = surprise_score + complexity_score - eval_gap - risk_penalty
    return WhiteSurpriseFilter(
        prefix=prefix,
        reply=reply,
        white_eval=white_eval,
        top_eval=top_eval,
        eval_gap=eval_gap,
        risk=risk,
        risk_eval=risk_eval,
        surprise_score=surprise_score,
        complexity_score=complexity_score,
        final_score=final_score,
    )


def _eval_score(eval_text: str | None) -> int | None:
    if eval_text is None:
        return 0
    text = eval_text.strip().upper()
    if text.startswith("+M"):
        return 1_000_000
    if text.startswith("-M"):
        return -1_000_000
    try:
        return int(float(text))
    except ValueError:
        return 0


def _eval_gap(top_eval: int | None, white_eval: int | None) -> int:
    if top_eval is None or white_eval is None:
        return 0
    return max(0, top_eval - white_eval)


def _surprise_score(
    popularity_count: int,
    popularity_rank: int | None,
    low_popularity_max: int,
) -> int:
    count_score = max(0, low_popularity_max - popularity_count + 1) * 20
    if popularity_count == 0:
        count_score += 20
    rank_score = min(30, (popularity_rank or 10) * 3)
    return count_score + rank_score


def _complexity_score(
    black_analysis: EngineAnalysis | None,
    white_analysis: EngineAnalysis | None,
) -> int:
    black_width = len(black_analysis.candidates) if black_analysis is not None else 0
    white_width = len(white_analysis.candidates) if white_analysis is not None else 0
    return min(60, 10 + black_width * 5 + white_width * 5)


def _risk_penalty(risk: str) -> int:
    if risk == "two_step_forced_loss":
        return 1_000
    if risk == "black_forced_mate":
        return 2_000
    return 0


def _is_forced_loss_eval(eval_text: str | None) -> bool:
    return eval_text is not None and eval_text.strip().upper().startswith("-M")


def _is_forced_mate_eval(eval_text: str | None) -> bool:
    return eval_text is not None and eval_text.strip().upper().startswith("+M")


def _is_empty(board: np.ndarray, move: tuple[int, int]) -> bool:
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == EMPTY


def _ensure_empty(board: np.ndarray, move: tuple[int, int], prefix: str) -> None:
    if not _is_empty(board, move):
        raise ValueError(f"white surprise reply is not empty: {prefix!r} + {move_to_code(move)!r}")


def _ascii_id(text: str) -> str:
    return "".join(char if char.isascii() and char.isalnum() else "-" for char in text).strip("-") or "prefix"
