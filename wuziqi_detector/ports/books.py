from __future__ import annotations

from typing import Protocol

import numpy as np


class OpeningBookPort(Protocol):
    def find_move(
        self,
        board: np.ndarray,
        own_color: int,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None,
    ) -> tuple[int, int] | None:
        ...


class AntiBookPort(Protocol):
    def blocks(
        self,
        move_history: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None,
        move: tuple[int, int] | None,
    ) -> bool:
        ...
