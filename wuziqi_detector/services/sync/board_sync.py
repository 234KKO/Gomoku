from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from wuziqi_detector.game_logic import BLACK, WHITE, BoardChange, opponent_color


@dataclass(frozen=True)
class BoardSyncDecision:
    accepted: bool
    reason: str
    move: tuple[int, int] | None = None
    should_cancel_recommendation: bool = False
    should_reset_vision_lock: bool = False
    should_retry_pending_auto_play: bool = False

    @classmethod
    def accept(
        cls,
        *,
        reason: str,
        move: tuple[int, int] | None = None,
        should_cancel_recommendation: bool = False,
    ) -> "BoardSyncDecision":
        return cls(
            accepted=True,
            reason=reason,
            move=move,
            should_cancel_recommendation=should_cancel_recommendation,
        )

    @classmethod
    def wait(
        cls,
        *,
        reason: str,
        should_reset_vision_lock: bool = False,
        should_retry_pending_auto_play: bool = False,
    ) -> "BoardSyncDecision":
        return cls(
            accepted=False,
            reason=reason,
            should_reset_vision_lock=should_reset_vision_lock,
            should_retry_pending_auto_play=should_retry_pending_auto_play,
        )


def expected_next_color(board) -> int:
    if board is None:
        return BLACK
    black_count = int(np.count_nonzero(board == BLACK))
    white_count = int(np.count_nonzero(board == WHITE))
    return BLACK if black_count == white_count else WHITE


def is_own_turn(board, own_color) -> bool:
    black_count = int(np.count_nonzero(board == BLACK))
    white_count = int(np.count_nonzero(board == WHITE))
    if own_color == BLACK:
        return black_count == white_count
    return black_count == white_count + 1


def is_opponent_move_during_own_turn(change, own_color, previous_board) -> bool:
    if change.kind != "normal_opponent_move" or previous_board is None:
        return False
    if is_missed_own_move_then_opponent_reply(change, own_color):
        return False
    return is_own_turn(previous_board, own_color)


def is_missed_own_move_then_opponent_reply(change, own_color) -> bool:
    if len(change.diff.added) != 2 or change.diff.removed:
        return False
    added_colors = [stone for _row, _col, stone in change.diff.added]
    return added_colors.count(own_color) == 1 and added_colors.count(opponent_color(own_color)) == 1


def thinking_change_signature(board, change):
    occupied = tuple(
        (int(row), int(col), int(board[row, col]))
        for row, col in np.argwhere(board != 0)
    )
    return (
        change.kind,
        tuple(change.diff.added),
        tuple(change.diff.removed),
        occupied,
    )


def is_stable_eligible_thinking_change(
    change: BoardChange,
    board,
    own_color,
    *,
    previous_board,
    is_legal_catchup_change: Callable[[BoardChange], bool] | None = None,
) -> bool:
    if change.diff.removed:
        return False
    if not change.diff.added:
        return False
    for row, col, stone in change.diff.added:
        if board[row, col] != stone:
            return False
    if is_legal_catchup_change is not None and is_legal_catchup_change(change):
        return True
    if change.kind == "board_changed_many" and not change.diff.removed:
        expected = expected_next_color(previous_board)
        if expected is None:
            return False
        expected_counts = {BLACK: 0, WHITE: 0}
        for index in range(len(change.diff.added)):
            color = expected if index % 2 == 0 else opponent_color(expected)
            expected_counts[color] += 1
        actual_counts = {
            BLACK: sum(1 for _row, _col, stone in change.diff.added if stone == BLACK),
            WHITE: sum(1 for _row, _col, stone in change.diff.added if stone == WHITE),
        }
        return actual_counts == expected_counts
    if change.kind not in {"normal_opponent_move", "own_move_confirmed"}:
        return False
    expected = expected_next_color(previous_board)
    if len(change.diff.added) == 1:
        row, col, stone = change.diff.added[0]
        if expected is not None and stone != expected:
            return False
        if change.kind == "normal_opponent_move":
            return stone == opponent_color(own_color)
        return stone == own_color
    if change.kind == "normal_opponent_move" and is_missed_own_move_then_opponent_reply(change, own_color):
        if expected is not None and expected != own_color:
            return False
        own_move_count = sum(1 for _row, _col, stone in change.diff.added if stone == own_color)
        opponent_move_count = sum(
            1 for _row, _col, stone in change.diff.added if stone == opponent_color(own_color)
        )
        return own_move_count == 1 and opponent_move_count == 1
    return False


def decide_thinking_board_observation(
    *,
    stones,
    thinking_snapshot,
    tracker_update,
    stable_candidate,
    own_color,
    previous_board,
    required_stable_frames: int = 2,
    is_legal_catchup_change: Callable[[BoardChange], bool] | None = None,
) -> tuple[BoardSyncDecision, tuple[object, int] | None]:
    if thinking_snapshot is not None and np.array_equal(stones, thinking_snapshot):
        return BoardSyncDecision.wait(reason="matches_thinking_snapshot"), None

    board = tracker_update.board
    change = tracker_update.change
    if thinking_snapshot is not None and np.array_equal(board, thinking_snapshot):
        return BoardSyncDecision.wait(reason="matches_thinking_snapshot"), None

    if not tracker_update.accepted:
        return (
            BoardSyncDecision.wait(
                reason=tracker_update.reason,
                should_reset_vision_lock=bool(getattr(tracker_update, "relock_requested", False)),
                should_retry_pending_auto_play=tracker_update.reason == "waiting_pending_move",
            ),
            None,
        )

    if tracker_update.reason == "recovered_after_obstruction":
        return (
            BoardSyncDecision.accept(
                reason="stable_thinking_change",
                move=change.move,
                should_cancel_recommendation=True,
            ),
            None,
        )

    if not is_stable_eligible_thinking_change(
        change,
        board,
        own_color,
        previous_board=previous_board,
        is_legal_catchup_change=is_legal_catchup_change,
    ):
        return BoardSyncDecision.wait(reason="unstable_thinking_change"), None

    signature = thinking_change_signature(board, change)
    candidate_signature, count = stable_candidate or (None, 0)
    count = count + 1 if candidate_signature == signature else 1
    next_candidate = (signature, count)
    if count < required_stable_frames:
        return BoardSyncDecision.wait(reason="waiting_stable_thinking_change"), next_candidate

    return (
        BoardSyncDecision.accept(
            reason="stable_thinking_change",
            move=change.move,
            should_cancel_recommendation=True,
        ),
        None,
    )
