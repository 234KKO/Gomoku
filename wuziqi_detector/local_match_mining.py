import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .counterbook import build_board, check_white_candidate, latest_eval_text, parse_gomocalc_moves
from .engine import EngineSettings
from .game_logic import BLACK, WHITE
from .opening_book import move_to_code
from .renjunet import RenjuNetGame, opening_candidates_from_games
from .white_surprise_book import (
    WhiteSurpriseCandidate,
    WhiteSurpriseFilter,
    WhiteSurprisePrefix,
    evaluate_safe_candidate,
    make_white_surprise_confirm_jobs,
)


@dataclass(frozen=True)
class LocalMatchMiningConfig:
    log_path: Path = Path("data/local_match/positions.jsonl")
    pending_path: Path = Path("data/books/white_surprise_book_mined_pending.jsonl")
    confirm_jobs_path: Path = Path("data/selfplay/jobs_white_surprise_mined_confirm.jsonl")
    rejected_path: Path = Path("data/books/white_surprise_book_mined_rejected.jsonl")
    max_popularity: int = 1
    max_eval_gap: int = 80
    min_final_score: int = 0
    black_timeout_ms: int = 7000
    risk_timeout_ms: int = 7000
    confirm_max_plies: int = 36
    confirm_timeout_ms: int = 3000
    source: str = "gomocalc_local"


@dataclass(frozen=True)
class LocalMatchMiningResult:
    accepted: bool
    reason: str
    prefix: str
    reply: str
    pending_written: bool = False
    confirm_written: bool = False
    pending_row: dict | None = None
    confirm_job: dict | None = None


def handle_match_event_payload(payload: dict, log_path: str | Path) -> dict:
    sequence = str(payload.get("sequence", "")).strip().lower()
    source = str(payload.get("source", "gomocalc_local")).strip() or "gomocalc_local"
    history = parse_gomocalc_moves(sequence)
    if move_to_sequence(history) != sequence:
        raise ValueError(f"invalid move sequence: {sequence!r}")

    row = {
        "event": "position",
        "source": source,
        "sequence": sequence,
        "move_count": len(history),
        "last_move": move_to_code((history[-1][0], history[-1][1])) if history else None,
        "last_color": _color_name(history[-1][2]) if history else None,
    }
    result = str(payload.get("result", "")).strip().lower()
    winner = str(payload.get("winner", "")).strip().lower()
    if result:
        row["result"] = result
    if winner:
        row["winner"] = winner
    if payload.get("batchIndex") is not None:
        row["batch_index"] = int(payload["batchIndex"])
    if payload.get("batchTarget") is not None:
        row["batch_target"] = int(payload["batchTarget"])
    key_fields = ("event", "sequence", "batch_index") if "batch_index" in row else ("event", "sequence")
    append_jsonl_unique(log_path, row, key_fields=key_fields)
    return {"ok": True, "sequence": sequence, "move_count": len(history)}


def mine_white_reply(
    sequence: str,
    engine,
    settings: EngineSettings,
    games: Iterable[RenjuNetGame],
    config: LocalMatchMiningConfig = LocalMatchMiningConfig(),
) -> LocalMatchMiningResult:
    history = parse_gomocalc_moves(sequence)
    if move_to_sequence(history) != sequence:
        raise ValueError(f"invalid move sequence: {sequence!r}")
    if len(history) < 2 or len(history) % 2 != 0:
        return LocalMatchMiningResult(False, "not_after_white_move", sequence, "")

    *prefix_history, reply_stone = history
    if reply_stone[2] != WHITE:
        return LocalMatchMiningResult(False, "not_white_reply", sequence, "")
    prefix = move_to_sequence(prefix_history)
    reply = move_to_code((reply_stone[0], reply_stone[1]))
    if len(prefix_history) % 2 != 1:
        return LocalMatchMiningResult(False, "prefix_not_black_turn", prefix, reply)
    if is_rejected_candidate(config.rejected_path, prefix, reply, "white"):
        return LocalMatchMiningResult(False, "rejected", prefix, reply)

    popularity = opening_candidates_from_games(
        games,
        prefix_history,
        min_count=1,
        max_candidates=None,
    )
    popularity_by_move = {move: count for move, count in popularity}
    rank_by_move = {move: index + 1 for index, (move, _count) in enumerate(popularity)}
    reply_move = (reply_stone[0], reply_stone[1])
    popularity_count = popularity_by_move.get(reply_move, 0)
    if popularity_count > config.max_popularity:
        return LocalMatchMiningResult(False, "popular", prefix, reply)

    board = build_board(prefix_history)
    check = check_white_candidate(
        board,
        prefix_history,
        reply_move,
        engine,
        settings,
        black_timeout_ms=config.black_timeout_ms,
    )
    if not check.safe:
        return LocalMatchMiningResult(False, "poison", prefix, reply)

    candidate = WhiteSurpriseCandidate(
        prefix=WhiteSurprisePrefix(
            id=_ascii_id(prefix),
            opening="local_gomocalc",
            source=config.source,
            prefix=prefix,
            verdict="mined",
        ),
        reply=reply,
        category="safe",
        popularity_count=popularity_count,
        popularity_rank=rank_by_move.get(reply_move),
        sources=("local_match_actual",),
        black_reply=move_to_code(check.opponent_move) if check.opponent_move is not None else None,
        black_eval=latest_eval_text(check.analysis),
        forced_mate_distance=check.forced_mate_distance,
    )
    filter_result = evaluate_safe_candidate(
        candidate.prefix,
        candidate.reply,
        engine,
        settings,
        popularity_count=candidate.popularity_count,
        popularity_rank=candidate.popularity_rank,
        low_popularity_max=config.max_popularity,
        risk_timeout_ms=config.risk_timeout_ms,
    )
    if filter_result.risk not in {"safe", "white_forced_mate", "no_black_reply"}:
        return LocalMatchMiningResult(False, filter_result.risk, prefix, reply)
    if filter_result.eval_gap > config.max_eval_gap:
        return LocalMatchMiningResult(False, "eval_gap", prefix, reply)
    if filter_result.final_score < config.min_final_score:
        return LocalMatchMiningResult(False, "low_score", prefix, reply)

    pending_row = _candidate_to_pending_row(candidate, filter_result)
    pending_written = append_jsonl_unique(
        config.pending_path,
        pending_row,
        key_fields=("prefix", "reply", "color"),
    )
    confirm_jobs = make_white_surprise_confirm_jobs(
        [filter_result],
        max_eval_gap=config.max_eval_gap,
        min_final_score=config.min_final_score,
        max_plies=config.confirm_max_plies,
        timeout_ms=config.confirm_timeout_ms,
    )
    confirm_job = confirm_jobs[0] if confirm_jobs else None
    confirm_written = (
        append_jsonl_unique(config.confirm_jobs_path, confirm_job, key_fields=("id",))
        if confirm_job is not None
        else False
    )
    return LocalMatchMiningResult(
        True,
        "accepted",
        prefix,
        reply,
        pending_written=pending_written,
        confirm_written=confirm_written,
        pending_row=pending_row,
        confirm_job=confirm_job,
    )


def append_jsonl_unique(path: str | Path, row: dict, key_fields: tuple[str, ...]) -> bool:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    row_key = tuple(row.get(field) for field in key_fields)
    if target.exists():
        with target.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                existing = json.loads(line)
                if tuple(existing.get(field) for field in key_fields) == row_key:
                    return False
    with target.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return True


def is_rejected_candidate(path: str | Path, prefix: str, reply: str, color: str) -> bool:
    source = Path(path)
    if not source.exists():
        return False
    target = (prefix, reply, color)
    with source.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            if (row.get("prefix"), row.get("reply"), row.get("color")) == target:
                return True
    return False


def move_to_sequence(history) -> str:
    return "".join(move_to_code((row, col)) for row, col, _stone in history)


def _candidate_to_pending_row(
    candidate: WhiteSurpriseCandidate,
    filter_result: WhiteSurpriseFilter,
) -> dict:
    return {
        "prefix": candidate.prefix.prefix,
        "reply": candidate.reply,
        "color": "white",
        "weight": 150,
        "source": f"white_surprise:{candidate.prefix.opening}:{candidate.prefix.source}",
        "verified": False,
        "category": candidate.category,
        "popularity_count": candidate.popularity_count,
        "popularity_rank": candidate.popularity_rank,
        "candidate_sources": list(candidate.sources),
        "white_eval": filter_result.white_eval,
        "top_eval": filter_result.top_eval,
        "eval_gap": filter_result.eval_gap,
        "risk": filter_result.risk,
        "risk_eval": filter_result.risk_eval,
        "surprise_score": filter_result.surprise_score,
        "complexity_score": filter_result.complexity_score,
        "final_score": filter_result.final_score,
        "black_reply": candidate.black_reply,
        "black_eval": candidate.black_eval,
        "forced_mate_distance": candidate.forced_mate_distance,
        "opening": candidate.prefix.opening,
        "opening_verdict": candidate.prefix.verdict,
    }


def _color_name(stone: int) -> str:
    if stone == BLACK:
        return "black"
    if stone == WHITE:
        return "white"
    return "unknown"


def _ascii_id(text: str) -> str:
    return "".join(char if char.isascii() and char.isalnum() else "-" for char in text).strip("-") or "prefix"
