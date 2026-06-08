import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .game_logic import BLACK, EMPTY, WHITE, MoveHistory


BOARD_SIZE = 15
MOVE_RE = re.compile(r"([a-oA-O])(1[0-5]|[1-9])")


@dataclass(frozen=True)
class BookEntry:
    sequence: str
    next: str
    color: int
    weight: int
    source: str
    verified: bool
    visit_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    poison_score: int = 0


@dataclass(frozen=True)
class AntiBookEntry:
    prefix: str
    bad_move: str
    reason: str
    black_eval: str
    source: str


@dataclass(frozen=True)
class _Transform:
    name: str
    apply: Callable[[tuple[int, int], int], tuple[int, int]]
    inverse_name: str


@dataclass(frozen=True)
class _StoredEntry:
    entry: BookEntry
    next_move: tuple[int, int]


@dataclass
class TrieNode:
    move: tuple[int, int] | None = None
    children: dict[tuple[int, int], "TrieNode"] = field(default_factory=dict)
    entries: list[_StoredEntry] = field(default_factory=list)
    weight: int = 0
    source: str = ""
    visit_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    poison_score: int = 0
    verified: bool = False
    best_reply: tuple[int, int] | None = None


TRANSFORMS = (
    _Transform("identity", lambda move, size: move, "identity"),
    _Transform("rot90", lambda move, size: (move[1], size - 1 - move[0]), "rot270"),
    _Transform("rot180", lambda move, size: (size - 1 - move[0], size - 1 - move[1]), "rot180"),
    _Transform("rot270", lambda move, size: (size - 1 - move[1], move[0]), "rot90"),
    _Transform("mirror_horizontal", lambda move, size: (move[0], size - 1 - move[1]), "mirror_horizontal"),
    _Transform("mirror_vertical", lambda move, size: (size - 1 - move[0], move[1]), "mirror_vertical"),
    _Transform("mirror_main_diagonal", lambda move, size: (move[1], move[0]), "mirror_main_diagonal"),
    _Transform(
        "mirror_anti_diagonal",
        lambda move, size: (size - 1 - move[1], size - 1 - move[0]),
        "mirror_anti_diagonal",
    ),
)
TRANSFORM_BY_NAME = {transform.name: transform for transform in TRANSFORMS}


def move_to_code(move: tuple[int, int], board_size: int = BOARD_SIZE) -> str:
    row, col = move
    return f"{chr(ord('a') + col)}{board_size - row}"


def code_to_move(code: str, board_size: int = BOARD_SIZE) -> tuple[int, int]:
    match = MOVE_RE.fullmatch(code.strip())
    if match is None:
        raise ValueError(f"invalid move code: {code!r}")
    col = ord(match.group(1).lower()) - ord("a")
    row = board_size - int(match.group(2))
    if not (0 <= row < board_size and 0 <= col < board_size):
        raise ValueError(f"move code out of range: {code!r}")
    return row, col


def history_to_sequence(history: MoveHistory) -> str:
    return "".join(move_to_code((row, col)) for row, col, _stone in history)


def sequence_to_moves(sequence: str) -> list[tuple[int, int]]:
    text = sequence.strip().lower()
    moves = [code_to_move(match.group(0)) for match in MOVE_RE.finditer(text)]
    if "".join(move_to_code(move) for move in moves) != text:
        raise ValueError(f"invalid move sequence: {sequence!r}")
    return moves


def load_book_entries(path: str | Path) -> list[BookEntry]:
    source = Path(path)
    entries: list[BookEntry] = []
    if not source.exists():
        return entries

    with source.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            entries.append(
                BookEntry(
                    sequence=str(row["sequence"]).strip().lower(),
                    next=str(row["next"]).strip().lower(),
                    color=_parse_color(row["color"]),
                    weight=int(row.get("weight", 0)),
                    source=str(row.get("source", "")),
                    verified=bool(row.get("verified", False)),
                    visit_count=int(row.get("visit_count", 0)),
                    win_count=int(row.get("win_count", 0)),
                    loss_count=int(row.get("loss_count", 0)),
                    poison_score=int(row.get("poison_score", 0)),
                )
            )
    return entries


def load_counter_book_entries(path: str | Path) -> list[BookEntry]:
    source = Path(path)
    entries: list[BookEntry] = []
    if not source.exists():
        return entries

    with source.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            entries.append(
                BookEntry(
                    sequence=str(row["prefix"]).strip().lower(),
                    next=str(row["reply"]).strip().lower(),
                    color=_parse_color(row["color"]),
                    weight=int(row.get("weight", 150)),
                    source=str(row.get("source", "counter_book")),
                    verified=bool(row.get("verified", False)),
                    visit_count=int(row.get("visit_count", 0)),
                    win_count=int(row.get("win_count", 0)),
                    loss_count=int(row.get("loss_count", 0)),
                    poison_score=int(row.get("poison_score", 0)),
                )
            )
    return entries


class OpeningBook:
    def __init__(
        self,
        entries: Iterable[BookEntry] = (),
        anti_entries: Iterable[AntiBookEntry] = (),
    ):
        self.root = TrieNode()
        for entry in entries:
            entry_moves = sequence_to_moves(entry.sequence)
            _canonical_sequence, transform = _canonical_moves(entry_moves)
            canonical_moves = [transform.apply(move, BOARD_SIZE) for move in entry_moves]
            next_move = transform.apply(code_to_move(entry.next), BOARD_SIZE)
            self._insert_entry(canonical_moves, _StoredEntry(entry=entry, next_move=next_move))
        self._anti_moves: set[tuple[str, tuple[int, int]]] = set()
        self._anti_sequences: set[tuple[tuple[int, int], ...]] = set()
        for entry in anti_entries:
            prefix_moves = sequence_to_moves(entry.prefix)
            canonical_sequence, transform = _canonical_moves(prefix_moves)
            bad_move = code_to_move(entry.bad_move)
            self._anti_moves.add((canonical_sequence, transform.apply(bad_move, BOARD_SIZE)))
            anti_sequence = tuple([*prefix_moves, bad_move])
            self._anti_sequences.add(anti_sequence)
            if len(prefix_moves) >= 3:
                for anti_transform in TRANSFORMS:
                    self._anti_sequences.add(
                        tuple(anti_transform.apply(move, BOARD_SIZE) for move in anti_sequence)
                    )

    def _insert_entry(self, moves: list[tuple[int, int]], stored: _StoredEntry) -> None:
        node = self.root
        for move in moves:
            node = node.children.setdefault(move, TrieNode(move=move))
        node.entries.append(stored)
        _refresh_node_metadata(node)

    def find_move(
        self,
        board: np.ndarray,
        own_color: int,
        move_history: MoveHistory | None,
    ) -> tuple[int, int] | None:
        if move_history is None:
            return None
        exact_sequence = history_to_sequence(move_history)
        if self.has_anti_sequence_prefix(move_history):
            return None
        _sequence, transform = _canonical_history(move_history)
        current_moves = tuple(transform.apply((row, col), BOARD_SIZE) for row, col, _stone in move_history)
        inverse_transform = TRANSFORM_BY_NAME[transform.inverse_name]
        node = _find_trie_node(self.root, current_moves)
        if node is None:
            return None
        candidates = [stored for stored in node.entries if stored.entry.color == own_color and stored.entry.verified]
        candidates.sort(
            key=lambda stored: (
                stored.entry.sequence != exact_sequence,
                -stored.entry.weight,
                move_to_code(stored.next_move),
                stored.entry.source,
            )
        )
        for stored in candidates:
            move = inverse_transform.apply(stored.next_move, BOARD_SIZE)
            if self.is_anti_move(move_history, move):
                continue
            if _is_empty(board, move):
                return move
        return None

    def is_anti_move(
        self,
        move_history: MoveHistory | None,
        move: tuple[int, int] | None,
    ) -> bool:
        if move_history is None or move is None:
            return False
        prefix_moves = tuple((row, col) for row, col, _stone in move_history)
        sequence, transform = _canonical_moves(list(prefix_moves))
        return (sequence, transform.apply(move, BOARD_SIZE)) in self._anti_moves

    def has_anti_sequence_prefix(self, move_history: MoveHistory | None) -> bool:
        if move_history is None:
            return False
        current_moves = tuple((row, col) for row, col, _stone in move_history)
        return _has_anti_sequence_prefix(current_moves, self._anti_sequences)


def load_anti_book_entries(path: str | Path) -> list[AntiBookEntry]:
    source = Path(path)
    entries: list[AntiBookEntry] = []
    if not source.exists():
        return entries

    with source.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            entries.append(
                AntiBookEntry(
                    prefix=str(row["prefix"]).strip().lower(),
                    bad_move=str(row["bad_move"]).strip().lower(),
                    reason=str(row.get("reason", "")),
                    black_eval=str(row.get("black_eval", "")),
                    source=str(row.get("source", "")),
                )
            )
    return entries


def _parse_color(value) -> int:
    if value in (BLACK, WHITE):
        return int(value)
    text = str(value).strip().lower()
    if text == "black":
        return BLACK
    if text == "white":
        return WHITE
    raise ValueError(f"invalid color: {value!r}")


def _is_empty(board: np.ndarray, move: tuple[int, int]) -> bool:
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == EMPTY


def _canonical_history(history: MoveHistory) -> tuple[str, _Transform]:
    return _canonical_moves([(row, col) for row, col, _stone in history])


def _canonical_moves(moves: list[tuple[int, int]]) -> tuple[str, _Transform]:
    options = []
    for index, transform in enumerate(TRANSFORMS):
        transformed = [transform.apply(move, BOARD_SIZE) for move in moves]
        options.append(("".join(move_to_code(move) for move in transformed), index, transform))
    sequence, _index, transform = min(options, key=lambda option: (option[0], option[1]))
    return sequence, transform


def _find_trie_node(
    root: TrieNode,
    moves: tuple[tuple[int, int], ...],
) -> TrieNode | None:
    node = root
    for move in moves:
        child = node.children.get(move)
        if child is None:
            return None
        node = child
    return node


def _refresh_node_metadata(node: TrieNode) -> None:
    if not node.entries:
        return

    best = min(
        node.entries,
        key=lambda stored: (
            not stored.entry.verified,
            -stored.entry.weight,
            stored.entry.poison_score,
            move_to_code(stored.next_move),
            stored.entry.source,
        ),
    )
    node.weight = best.entry.weight
    node.source = best.entry.source
    node.visit_count = sum(stored.entry.visit_count for stored in node.entries)
    node.win_count = sum(stored.entry.win_count for stored in node.entries)
    node.loss_count = sum(stored.entry.loss_count for stored in node.entries)
    node.poison_score = max(stored.entry.poison_score for stored in node.entries)
    node.verified = any(stored.entry.verified for stored in node.entries)
    node.best_reply = best.next_move


def _has_anti_sequence_prefix(
    current_moves: tuple[tuple[int, int], ...],
    anti_sequences: set[tuple[tuple[int, int], ...]],
) -> bool:
    return any(
        len(anti_sequence) <= len(current_moves)
        and current_moves[: len(anti_sequence)] == anti_sequence
        for anti_sequence in anti_sequences
    )
