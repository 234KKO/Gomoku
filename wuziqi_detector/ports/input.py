from __future__ import annotations

from typing import Protocol


class BoardClickPort(Protocol):
    def click(self, screen_point: tuple[int, int], click_mode: str) -> bool:
        ...
