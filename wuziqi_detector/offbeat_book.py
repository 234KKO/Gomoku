import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .game_logic import BLACK, WHITE, MoveHistory
from .opening_book import AntiBookEntry, OpeningBook, sequence_to_moves


SAFE_RISKS = {"safe", "white_forced_mate", "no_black_reply"}


@dataclass(frozen=True)
class OffbeatPromotionSummary:
    seen: int
    existing: int
    promoted: int
    skipped_existing: int
    skipped_rejected: int
    skipped_anti_book: int
    skipped_filter: int
    removed_rejected: int


def promote_white_offbeat_book(
    pending_paths: Iterable[str | Path],
    output_path: str | Path,
    anti_entries: Iterable[AntiBookEntry] = (),
    rejected_paths: Iterable[str | Path] = (),
    max_popularity: int = 1,
    max_eval_gap: int = 80,
    min_final_score: int = 0,
    promotion_weight: int = 180,
) -> OffbeatPromotionSummary:
    output = Path(output_path)
    rejected_keys = _load_rejected_keys(rejected_paths)
    loaded_existing_rows = _load_jsonl_rows(output)
    existing_rows = [row for row in loaded_existing_rows if _row_key(row) not in rejected_keys]
    existing_keys = {_row_key(row) for row in existing_rows}
    anti_book = OpeningBook(anti_entries=anti_entries)

    seen = 0
    promoted_rows: list[dict] = []
    skipped_existing = 0
    skipped_rejected = 0
    skipped_anti_book = 0
    skipped_filter = 0
    removed_rejected = len(loaded_existing_rows) - len(existing_rows)

    for pending_path in [Path(path) for path in pending_paths]:
        for row in _load_jsonl_rows(pending_path):
            seen += 1
            if not _is_promotable(row, max_popularity, max_eval_gap, min_final_score):
                skipped_filter += 1
                continue
            key = _row_key(row)
            if key in rejected_keys:
                skipped_rejected += 1
                continue
            if key in existing_keys:
                skipped_existing += 1
                continue
            if anti_book.is_anti_move(_history_from_prefix(str(row["prefix"])), _reply_move(str(row["reply"]))):
                skipped_anti_book += 1
                continue

            promoted_row = _promoted_row(row, pending_path, promotion_weight)
            promoted_rows.append(promoted_row)
            existing_keys.add(key)

    output.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl_rows(output, [*existing_rows, *promoted_rows])
    return OffbeatPromotionSummary(
        seen=seen,
        existing=len(existing_rows),
        promoted=len(promoted_rows),
        skipped_existing=skipped_existing,
        skipped_rejected=skipped_rejected,
        skipped_anti_book=skipped_anti_book,
        skipped_filter=skipped_filter,
        removed_rejected=removed_rejected,
    )


def _load_jsonl_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl_rows(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def _load_rejected_keys(paths: Iterable[str | Path]) -> set[tuple[str, str]]:
    rejected: set[tuple[str, str]] = set()
    for path in [Path(path) for path in paths]:
        for row in _load_jsonl_rows(path):
            if str(row.get("color", "white")).lower() == "white":
                rejected.add(_row_key(row))
    return rejected


def _is_promotable(row: dict, max_popularity: int, max_eval_gap: int, min_final_score: int) -> bool:
    if str(row.get("color", "white")).lower() != "white":
        return False
    if row.get("category") != "safe":
        return False
    if row.get("risk", "safe") not in SAFE_RISKS:
        return False
    if _int_value(row.get("popularity_count"), default=max_popularity + 1) > max_popularity:
        return False
    if _int_value(row.get("eval_gap"), default=max_eval_gap + 1) > max_eval_gap:
        return False
    if _int_value(row.get("final_score"), default=min_final_score - 1) < min_final_score:
        return False
    black_eval = str(row.get("black_eval", "")).strip()
    if black_eval.upper().startswith("+M"):
        return False
    return "prefix" in row and "reply" in row


def _promoted_row(row: dict, pending_path: Path, promotion_weight: int) -> dict:
    promoted = {
        "prefix": str(row["prefix"]).strip().lower(),
        "reply": str(row["reply"]).strip().lower(),
        "color": "white",
        "weight": promotion_weight,
        "source": f"white_offbeat:{row.get('source', 'unknown')}",
        "verified": True,
        "category": row.get("category"),
        "popularity_count": row.get("popularity_count"),
        "eval_gap": row.get("eval_gap"),
        "risk": row.get("risk"),
        "final_score": row.get("final_score"),
        "black_eval": row.get("black_eval"),
        "promotion": "white_offbeat",
        "verification": str(pending_path).replace("\\", "/"),
    }
    if "opening" in row:
        promoted["opening"] = row["opening"]
    return promoted


def _row_key(row: dict) -> tuple[str, str]:
    return str(row.get("prefix", "")).strip().lower(), str(row.get("reply", "")).strip().lower()


def _history_from_prefix(prefix: str) -> MoveHistory:
    return [
        (row, col, BLACK if index % 2 == 0 else WHITE)
        for index, (row, col) in enumerate(sequence_to_moves(prefix))
    ]


def _reply_move(reply: str) -> tuple[int, int]:
    moves = sequence_to_moves(reply)
    if len(moves) != 1:
        raise ValueError(f"invalid reply: {reply!r}")
    return moves[0]


def _int_value(value, default: int) -> int:
    if value is None:
        return default
    return int(value)
