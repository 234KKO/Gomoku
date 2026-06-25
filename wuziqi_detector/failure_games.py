from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from wuziqi_detector.game_logic import BLACK, EMPTY, WHITE, MoveHistory
from wuziqi_detector.opening_book import history_to_sequence, sequence_to_moves

DEFAULT_FAILURE_GAMES_PATH = Path("data/failure_games.jsonl")


@dataclass(frozen=True)
class FailureGameRecord:
    id: str
    sequence: str
    reason: str
    own_color: int
    move_count: int
    eval: str = ""
    created_at: str = ""
    source: str = "manual"


def history_from_sequence(sequence: str) -> MoveHistory:
    return [
        (row, col, BLACK if index % 2 == 0 else WHITE)
        for index, (row, col) in enumerate(sequence_to_moves(sequence))
    ]


def board_at_ply(
    history: Iterable[tuple[int, int, int]],
    ply: int,
    board_size: int = 15,
) -> np.ndarray:
    board = np.full((board_size, board_size), EMPTY, dtype=np.uint8)
    for row, col, stone in list(history)[: max(0, int(ply))]:
        if 0 <= row < board_size and 0 <= col < board_size:
            board[row, col] = int(stone)
    return board


def create_failure_record(
    history: Iterable[tuple[int, int, int]],
    *,
    reason: str,
    own_color: int,
    eval_text: str = "",
    source: str = "manual",
    now: Callable[[], datetime] | None = None,
) -> FailureGameRecord:
    moves = list(history)
    created_at_dt = (now or datetime.now)()
    created_at = created_at_dt.isoformat()
    sequence = history_to_sequence(moves)
    return FailureGameRecord(
        id=f"{created_at_dt.strftime('%Y%m%d-%H%M%S')}-{len(moves):04d}",
        sequence=sequence,
        reason=str(reason),
        own_color=int(own_color),
        move_count=len(moves),
        eval=str(eval_text or ""),
        created_at=created_at,
        source=str(source),
    )


def append_failure_record(path: str | Path, record: FailureGameRecord) -> bool:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if any(existing.sequence == record.sequence for existing in load_failure_records(destination)):
        return False
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return True


def import_failure_sequence(
    path: str | Path,
    sequence: str,
    *,
    own_color: int = WHITE,
    reason: str = "imported",
    source: str = "import",
    now: Callable[[], datetime] | None = None,
) -> tuple[FailureGameRecord, bool]:
    history = history_from_sequence(sequence)
    if not history:
        raise ValueError("empty failure game sequence")
    record = create_failure_record(
        history,
        reason=reason,
        own_color=own_color,
        source=source,
        now=now,
    )
    return record, append_failure_record(path, record)


def load_failure_records(path: str | Path) -> list[FailureGameRecord]:
    source = Path(path)
    if not source.exists():
        return []

    records: list[FailureGameRecord] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            record = FailureGameRecord(
                id=str(payload["id"]),
                sequence=str(payload["sequence"]).strip().lower(),
                reason=str(payload.get("reason", "manual")),
                own_color=int(payload.get("own_color", WHITE)),
                move_count=int(payload.get("move_count", 0)),
                eval=str(payload.get("eval", "")),
                created_at=str(payload.get("created_at", "")),
                source=str(payload.get("source", "manual")),
            )
            sequence_to_moves(record.sequence)
        except Exception:
            continue
        records.append(record)
    return records
