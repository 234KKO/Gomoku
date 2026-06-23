from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wuziqi_detector.domain.model import AutoPlayState, RecommendationResult


@dataclass(frozen=True)
class AutoPlayDecision:
    should_click: bool
    reason: str
    move: tuple[int, int] | None
    next_state: AutoPlayState


@dataclass(frozen=True)
class AutoPlayPolicy:
    enabled: bool

    def decide(
        self,
        *,
        board: np.ndarray,
        own_color: int,
        result: RecommendationResult,
        state: AutoPlayState,
        request_id: int,
    ) -> AutoPlayDecision:
        del own_color
        if not self.enabled:
            return AutoPlayDecision(False, "disabled", None, state)
        if result.move is None:
            return AutoPlayDecision(False, "no_move", None, state)
        row, col = result.move
        if not (0 <= row < board.shape[0] and 0 <= col < board.shape[1]):
            return AutoPlayDecision(False, "out_of_bounds", None, state)
        if board[row, col] != 0:
            return AutoPlayDecision(False, "occupied", None, state)
        next_state = AutoPlayState(pending_move=(row, col), played_request_id=request_id)
        return AutoPlayDecision(True, "ready", (row, col), next_state)
