from dataclasses import dataclass

import numpy as np

from .detector import UNKNOWN_STONE
from .game_logic import BLACK, WHITE, BoardChange, classify_board_change

MIN_FAST_EVENT_CONFIDENCE = 0.82
NEARBY_UNTRUSTED_RADIUS = 1
NEARBY_LOW_CONFIDENCE_THRESHOLD = 0.25


@dataclass(frozen=True)
class FastMoveEvent:
    board: np.ndarray
    change: BoardChange
    reason: str = "fast_single_move"


def detect_fast_move_event(
    previous_board: np.ndarray | None,
    observed_board: np.ndarray,
    own_color: int,
    recommended_move: tuple[int, int] | None = None,
    confidence: np.ndarray | None = None,
) -> FastMoveEvent | None:
    if previous_board is None:
        return None
    if observed_board is None or previous_board.shape != observed_board.shape:
        return None
    if confidence is None:
        return None

    board = _merge_unknown(previous_board, observed_board)
    change = classify_board_change(previous_board, board, own_color, recommended_move)
    if len(change.diff.added) != 1 or change.diff.removed:
        return None

    row, col, stone = change.diff.added[0]
    if stone != _expected_next_color(previous_board):
        return None
    if _candidate_low_confidence(row, col, confidence):
        return None
    if _nearby_untrusted(row, col, observed_board, confidence):
        return None

    return FastMoveEvent(board=board.copy(), change=change)


def _merge_unknown(previous_board: np.ndarray, observed_board: np.ndarray) -> np.ndarray:
    board = observed_board.copy()
    unknown_mask = board == UNKNOWN_STONE
    if np.any(unknown_mask):
        board[unknown_mask] = previous_board[unknown_mask]
    return board


def _expected_next_color(board: np.ndarray) -> int:
    black_count = int(np.count_nonzero(board == BLACK))
    white_count = int(np.count_nonzero(board == WHITE))
    return BLACK if black_count == white_count else WHITE


def _candidate_low_confidence(row: int, col: int, confidence: np.ndarray | None) -> bool:
    if confidence is None:
        return False
    return float(confidence[row, col]) < MIN_FAST_EVENT_CONFIDENCE


def _nearby_untrusted(
    row: int,
    col: int,
    observed_board: np.ndarray,
    confidence: np.ndarray | None,
) -> bool:
    for nearby_row, nearby_col in _nearby_points(row, col, observed_board.shape):
        if nearby_row == row and nearby_col == col:
            continue
        if int(observed_board[nearby_row, nearby_col]) == UNKNOWN_STONE:
            return True
        if confidence is not None and float(confidence[nearby_row, nearby_col]) < NEARBY_LOW_CONFIDENCE_THRESHOLD:
            return True
    return False


def _nearby_points(row: int, col: int, shape: tuple[int, ...]):
    row_count, col_count = int(shape[0]), int(shape[1])
    row_start = max(0, row - NEARBY_UNTRUSTED_RADIUS)
    row_end = min(row_count, row + NEARBY_UNTRUSTED_RADIUS + 1)
    col_start = max(0, col - NEARBY_UNTRUSTED_RADIUS)
    col_end = min(col_count, col + NEARBY_UNTRUSTED_RADIUS + 1)
    for nearby_row in range(row_start, row_end):
        for nearby_col in range(col_start, col_end):
            yield nearby_row, nearby_col
