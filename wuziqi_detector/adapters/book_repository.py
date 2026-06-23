from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from wuziqi_detector.opening_book import (
    OpeningBook,
    load_anti_book_entries,
    load_book_entries,
    load_counter_book_entries,
)


BookFactory = Callable[[], object]


class BookRepository:
    def __init__(self, book_factory: BookFactory | None = None, paths: tuple[Path, ...] | None = None):
        self._book_factory = book_factory or self._default_factory(paths)
        self._book = self._book_factory()

    @staticmethod
    def _default_factory(paths: tuple[Path, ...] | None):
        def load_book():
            entries = []
            for path in paths or ():
                entries.extend(load_book_entries(path))
            return OpeningBook(entries=entries)

        return load_book

    @classmethod
    def from_entry_paths(
        cls,
        *,
        book_paths: tuple[Path, ...] = (),
        counter_paths: tuple[Path, ...] = (),
        anti_paths: tuple[Path, ...] = (),
    ) -> BookRepository:
        def load_book():
            entries = []
            for path in book_paths:
                entries.extend(load_book_entries(path))
            for path in counter_paths:
                entries.extend(load_counter_book_entries(path))
            anti_entries = []
            for path in anti_paths:
                anti_entries.extend(load_anti_book_entries(path))
            return OpeningBook(entries=entries, anti_entries=anti_entries)

        return cls(book_factory=load_book)

    def find_move(
        self,
        board: np.ndarray,
        own_color: int,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None,
    ) -> tuple[int, int] | None:
        if hasattr(self._book, "find_move"):
            return self._book.find_move(board, own_color, move_history)
        return self._book.choose(board, own_color, move_history)

    def blocks(
        self,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None,
        move: tuple[int, int] | None,
    ) -> bool:
        return bool(self._book.is_anti_move(move_history, move))
