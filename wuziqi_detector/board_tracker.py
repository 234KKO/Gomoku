from dataclasses import dataclass

import numpy as np

from .detector import UNKNOWN_STONE
from .game_logic import BLACK, EMPTY, WHITE, BoardChange, MoveHistory, classify_board_change, update_move_history

TRACKING_OK = "tracking_ok"
OCCLUDED = "occluded"

LEGAL_MOVE_NEIGHBOR_RADIUS = 4
DEFAULT_RELOCK_AFTER_OBSTRUCTED = 3
MAX_LEGAL_CATCHUP_MOVES = 4
MIN_NEW_GAME_PREVIOUS_STONES = 5
MAX_NEW_GAME_STONES = 2
NEW_GAME_CONFIRMATION_FRAMES = 2
DEFAULT_STABLE_MOVE_FRAMES = 1
NEARBY_UNTRUSTED_RADIUS = 0
NEARBY_LOW_CONFIDENCE_THRESHOLD = 0.25


@dataclass(frozen=True)
class BoardTrackerUpdate:
    accepted: bool
    board: np.ndarray
    change: BoardChange
    state: str
    reason: str = ""
    relock_requested: bool = False


class BoardTracker:
    def __init__(
        self,
        committed_board: np.ndarray | None = None,
        move_history: MoveHistory | None = None,
        relock_after_obstructed: int = DEFAULT_RELOCK_AFTER_OBSTRUCTED,
        stable_move_frames: int = DEFAULT_STABLE_MOVE_FRAMES,
    ):
        self.committed_board = committed_board.copy() if committed_board is not None else None
        self.move_history = list(move_history or [])
        self.relock_after_obstructed = max(1, relock_after_obstructed)
        self.stable_move_frames = max(1, int(stable_move_frames))
        self.obstructed_frames = 0
        self.state = TRACKING_OK
        self.recovery_signature = None
        self.recovery_frames = 0
        self.new_game_signature = None
        self.new_game_frames = 0
        self.pending_move_signature = None
        self.pending_move_frames = 0

    def reset(self):
        self.committed_board = None
        self.move_history = []
        self.obstructed_frames = 0
        self.state = TRACKING_OK
        self.recovery_signature = None
        self.recovery_frames = 0
        self.new_game_signature = None
        self.new_game_frames = 0
        self.pending_move_signature = None
        self.pending_move_frames = 0

    def observe(
        self,
        observed_board: np.ndarray,
        own_color: int,
        recommended_move: tuple[int, int] | None = None,
        pending_move: tuple[int, int] | None = None,
        confidence: np.ndarray | None = None,
        skip_stability: bool = False,
    ) -> BoardTrackerUpdate:
        raw_board = self._merge_unknown(observed_board)
        raw_change = classify_board_change(self.committed_board, raw_board, own_color, recommended_move)
        was_occluded = self.state == OCCLUDED
        possible_new_game = self._possible_new_game_signature(raw_board, raw_change)
        if possible_new_game is not None:
            self._clear_pending_move_confirmation()
            self.new_game_frames = (
                self.new_game_frames + 1 if self.new_game_signature == possible_new_game else 1
            )
            self.new_game_signature = possible_new_game
            if self.new_game_frames < NEW_GAME_CONFIRMATION_FRAMES:
                self.state = OCCLUDED
                self.recovery_signature = None
                self.recovery_frames = 0
                return BoardTrackerUpdate(
                    accepted=False,
                    board=self._fallback_board(raw_board),
                    change=raw_change,
                    state=self.state,
                    reason="possible_new_game",
                )

            initial_change = classify_board_change(None, raw_board, own_color, recommended_move)
            self.obstructed_frames = 0
            self.state = TRACKING_OK
            self.recovery_signature = None
            self.recovery_frames = 0
            self.new_game_signature = None
            self.new_game_frames = 0
            self.move_history = update_move_history([], initial_change, raw_board)
            self.committed_board = raw_board.copy()
            return BoardTrackerUpdate(
                accepted=True,
                board=raw_board.copy(),
                change=initial_change,
                state=self.state,
                reason="new_game",
            )

        self.new_game_signature = None
        self.new_game_frames = 0

        raw_large_recovery_candidate = (
            was_occluded
            and self.obstructed_frames >= self.relock_after_obstructed
            and self._is_large_additive_recovery_candidate(raw_board, raw_change)
        )
        raw_mixed_recovery_candidate = (
            was_occluded
            and self.obstructed_frames >= self.relock_after_obstructed
            and self._is_mixed_resync_recovery_candidate(raw_board, raw_change)
        )
        if raw_large_recovery_candidate or raw_mixed_recovery_candidate:
            board = raw_board
            change = raw_change
            preserved_committed_stones = False
            large_recovery_candidate = raw_large_recovery_candidate
            mixed_recovery_candidate = raw_mixed_recovery_candidate
        else:
            board, preserved_committed_stones = self._preserve_committed_stones(raw_board)
            change = classify_board_change(self.committed_board, board, own_color, recommended_move)
            large_recovery_candidate = (
                was_occluded
                and self.obstructed_frames >= self.relock_after_obstructed
                and self._is_large_additive_recovery_candidate(board, change)
            )
            mixed_recovery_candidate = (
                was_occluded
                and self.obstructed_frames >= self.relock_after_obstructed
                and self._is_mixed_resync_recovery_candidate(board, change)
            )

        sticky_multi_recovery_candidate = (
            preserved_committed_stones
            and was_occluded
            and self.obstructed_frames >= self.relock_after_obstructed
            and self.is_legal_catchup_change(change)
        )
        low_confidence, confidence_reason = self._confidence_rejection_reason(raw_change, confidence)
        if low_confidence:
            self._clear_pending_move_confirmation()
            self.obstructed_frames += 1
            self.state = OCCLUDED
            self.recovery_signature = None
            self.recovery_frames = 0
            fallback_board = self._fallback_board(board)
            return BoardTrackerUpdate(
                accepted=False,
                board=fallback_board,
                change=raw_change,
                state=self.state,
                reason=confidence_reason,
                relock_requested=self.obstructed_frames >= self.relock_after_obstructed,
            )

        if preserved_committed_stones and len(change.diff.added) > 1 and not sticky_multi_recovery_candidate:
            self._clear_pending_move_confirmation()
            self.obstructed_frames += 1
            self.state = OCCLUDED
            self.recovery_signature = None
            self.recovery_frames = 0
            reason = "mixed_add_remove" if raw_change.diff.added and raw_change.diff.removed else "preserved_committed_stones_many_added"
            return BoardTrackerUpdate(
                accepted=False,
                board=self._fallback_board(raw_board),
                change=raw_change,
                state=self.state,
                reason=reason,
                relock_requested=self.obstructed_frames >= self.relock_after_obstructed,
            )

        if preserved_committed_stones and change.kind == "no_change":
            self._clear_pending_move_confirmation()
            return BoardTrackerUpdate(
                accepted=False,
                board=self._fallback_board(board),
                change=change,
                state=self.state,
                reason="preserved_committed_stones",
            )

        low_confidence, confidence_reason = self._confidence_rejection_reason(change, confidence)
        if low_confidence:
            self._clear_pending_move_confirmation()
            self.obstructed_frames += 1
            self.state = OCCLUDED
            self.recovery_signature = None
            self.recovery_frames = 0
            fallback_board = self._fallback_board(board)
            return BoardTrackerUpdate(
                accepted=False,
                board=fallback_board,
                change=change,
                state=self.state,
                reason=confidence_reason,
                relock_requested=self.obstructed_frames >= self.relock_after_obstructed,
            )

        nearby_untrusted, nearby_reason = self._nearby_untrusted_rejection_reason(
            change,
            observed_board,
            confidence,
        )
        if nearby_untrusted:
            self._clear_pending_move_confirmation()
            self.obstructed_frames += 1
            self.state = OCCLUDED
            self.recovery_signature = None
            self.recovery_frames = 0
            fallback_board = self._fallback_board(board)
            return BoardTrackerUpdate(
                accepted=False,
                board=fallback_board,
                change=change,
                state=self.state,
                reason=nearby_reason,
                relock_requested=self.obstructed_frames >= self.relock_after_obstructed,
            )

        obstructed, reason = self._obstruction_reason(change)
        if obstructed and not (large_recovery_candidate or mixed_recovery_candidate):
            self._clear_pending_move_confirmation()
            self.obstructed_frames += 1
            self.state = OCCLUDED
            self.recovery_signature = None
            self.recovery_frames = 0
            fallback_board = self._fallback_board(board)
            return BoardTrackerUpdate(
                accepted=False,
                board=fallback_board,
                change=change,
                state=self.state,
                reason=reason,
                relock_requested=self.obstructed_frames >= self.relock_after_obstructed,
            )

        accepted_reason = "preserved_committed_stones" if preserved_committed_stones else ""
        if (
            (self.state == OCCLUDED or large_recovery_candidate or mixed_recovery_candidate)
            and self.committed_board is not None
            and (self._recovery_requires_confirmation(change) or sticky_multi_recovery_candidate)
            and not self._is_pending_move_confirmation(change, pending_move, own_color)
        ):
            signature = self._recovery_signature(change)
            if signature is not None:
                self.recovery_frames = self.recovery_frames + 1 if self.recovery_signature == signature else 1
                self.recovery_signature = signature
                if self.recovery_frames < 2:
                    self.state = OCCLUDED
                    return BoardTrackerUpdate(
                        accepted=False,
                        board=self._fallback_board(board),
                        change=change,
                        state=OCCLUDED,
                        reason="recovering_after_obstruction",
                    )
                accepted_reason = "recovered_after_obstruction"
            else:
                self.recovery_signature = None
                self.recovery_frames = 0

        pending_wait_reason = self._pending_move_wait_reason(board, change, own_color, pending_move)
        if pending_wait_reason is not None:
            self._clear_pending_move_confirmation()
            self.state = OCCLUDED
            return BoardTrackerUpdate(
                accepted=False,
                board=self._fallback_board(board),
                change=change,
                state=self.state,
                reason=pending_wait_reason,
            )

        if (
            not skip_stability
            and not was_occluded
            and self._requires_move_confirmation(change)
            and not self._stable_move_confirmed(change)
        ):
            return BoardTrackerUpdate(
                accepted=False,
                board=self._fallback_board(board),
                change=change,
                state=TRACKING_OK,
                reason="pending_move_confirmation",
            )

        self._clear_pending_move_confirmation()
        self.obstructed_frames = 0
        self.state = TRACKING_OK
        self.recovery_signature = None
        self.recovery_frames = 0
        self.move_history = update_move_history(self.move_history, change, board)
        self.committed_board = board.copy()
        return BoardTrackerUpdate(
            accepted=True,
            board=board.copy(),
            change=change,
            state=self.state,
            reason=accepted_reason,
        )

    def _possible_new_game_signature(self, board: np.ndarray, change: BoardChange):
        if self.committed_board is None:
            return None
        if change.kind in {"initial", "no_change"}:
            return None
        previous_count = int(np.count_nonzero(self.committed_board != 0))
        current_count = int(np.count_nonzero(board != 0))
        if previous_count < MIN_NEW_GAME_PREVIOUS_STONES:
            return None
        if current_count > MAX_NEW_GAME_STONES:
            return None
        if not self._has_plausible_opening_counts(board):
            return None
        return tuple((int(row), int(col), int(board[row, col])) for row, col in np.argwhere(board != 0))

    def _has_plausible_opening_counts(self, board: np.ndarray) -> bool:
        black_count = int(np.count_nonzero(board == BLACK))
        white_count = int(np.count_nonzero(board == WHITE))
        return black_count == white_count or black_count == white_count + 1

    def _merge_unknown(self, observed_board: np.ndarray) -> np.ndarray:
        board = observed_board.copy()
        unknown_mask = board == UNKNOWN_STONE
        if not np.any(unknown_mask):
            return board
        if self.committed_board is not None and self.committed_board.shape == board.shape:
            board[unknown_mask] = self.committed_board[unknown_mask]
        else:
            board[unknown_mask] = 0
        return board

    def _preserve_committed_stones(self, observed_board: np.ndarray) -> tuple[np.ndarray, bool]:
        board = observed_board.copy()
        if self.committed_board is None or self.committed_board.shape != board.shape:
            return board, False

        committed_mask = self.committed_board != EMPTY
        changed_committed_mask = committed_mask & (board != self.committed_board)
        if not np.any(changed_committed_mask):
            return board, False

        board[changed_committed_mask] = self.committed_board[changed_committed_mask]
        return board, True

    def _fallback_board(self, observed_board: np.ndarray) -> np.ndarray:
        if self.committed_board is not None:
            return self.committed_board.copy()
        return observed_board.copy()

    def _obstruction_reason(self, change: BoardChange) -> tuple[bool, str]:
        if self.committed_board is None:
            return False, ""
        if change.kind == "board_changed_many":
            if self.is_legal_catchup_change(change):
                return False, ""
            return True, "board_changed_many"
        if change.kind == "undo_detected":
            if change.diff.added:
                return True, "mixed_add_remove"
            if len(change.diff.removed) > 2:
                return True, "too_many_removed"
            if change.diff.removed:
                return True, "missing_committed_stone"
            return False, ""
        if len(change.diff.added) == 1 and not change.diff.removed:
            row, col, stone = change.diff.added[0]
            expected = self._expected_next_color()
            if expected is not None and stone != expected:
                return True, "unexpected_color"
            if self._is_far_from_existing_stones(row, col):
                return True, "far_added_stone"
        return False, ""

    def _confidence_rejection_reason(
        self,
        change: BoardChange,
        confidence: np.ndarray | None,
    ) -> tuple[bool, str]:
        if confidence is None:
            return False, ""
        for row, col, _stone in change.diff.added:
            if float(confidence[row, col]) < 0.82:
                return True, "low_confidence_added_stone"
        for row, col, _stone in change.diff.removed:
            if float(confidence[row, col]) < 0.82:
                return True, "low_confidence_removed_stone"
        return False, ""

    def _nearby_untrusted_rejection_reason(
        self,
        change: BoardChange,
        observed_board: np.ndarray,
        confidence: np.ndarray | None,
    ) -> tuple[bool, str]:
        if self.committed_board is None:
            return False, ""
        if change.diff.removed or not change.diff.added:
            return False, ""

        for row, col, _stone in change.diff.added:
            for nearby_row, nearby_col in self._nearby_points(row, col, observed_board.shape):
                if nearby_row == row and nearby_col == col:
                    continue
                if int(observed_board[nearby_row, nearby_col]) == UNKNOWN_STONE:
                    return True, "nearby_low_confidence"
                if confidence is not None and float(confidence[nearby_row, nearby_col]) < NEARBY_LOW_CONFIDENCE_THRESHOLD:
                    return True, "nearby_low_confidence"
        return False, ""

    def _pending_move_wait_reason(
        self,
        board: np.ndarray,
        change: BoardChange,
        own_color: int,
        pending_move: tuple[int, int] | None,
    ) -> str | None:
        if pending_move is None:
            return None
        if change.kind != "no_change":
            return None
        if not self._is_own_turn(board, own_color):
            return None
        row, col = pending_move
        if not (0 <= row < board.shape[0] and 0 <= col < board.shape[1]):
            return None
        if board[row, col] != EMPTY:
            return None
        return "waiting_pending_move"

    def _is_pending_move_confirmation(
        self,
        change: BoardChange,
        pending_move: tuple[int, int] | None,
        own_color: int,
    ) -> bool:
        if pending_move is None:
            return False
        if len(change.diff.added) != 1 or change.diff.removed:
            return False
        row, col, stone = change.diff.added[0]
        return (row, col) == pending_move and stone == own_color

    def _is_own_turn(self, board: np.ndarray, own_color: int) -> bool:
        black_count = int(np.count_nonzero(board == BLACK))
        white_count = int(np.count_nonzero(board == WHITE))
        if own_color == BLACK:
            return black_count == white_count
        return black_count == white_count + 1

    def _nearby_points(self, row: int, col: int, shape: tuple[int, ...]):
        row_count, col_count = int(shape[0]), int(shape[1])
        row_start = max(0, row - NEARBY_UNTRUSTED_RADIUS)
        row_end = min(row_count, row + NEARBY_UNTRUSTED_RADIUS + 1)
        col_start = max(0, col - NEARBY_UNTRUSTED_RADIUS)
        col_end = min(col_count, col + NEARBY_UNTRUSTED_RADIUS + 1)
        for nearby_row in range(row_start, row_end):
            for nearby_col in range(col_start, col_end):
                yield nearby_row, nearby_col

    def _requires_move_confirmation(self, change: BoardChange) -> bool:
        if self.stable_move_frames <= 1:
            return False
        if len(change.diff.added) != 1 or change.diff.removed:
            return False
        return change.kind in {"normal_opponent_move", "own_move_confirmed"}

    def _stable_move_confirmed(self, change: BoardChange) -> bool:
        signature = self._move_confirmation_signature(change)
        self.pending_move_frames = self.pending_move_frames + 1 if self.pending_move_signature == signature else 1
        self.pending_move_signature = signature
        return self.pending_move_frames >= self.stable_move_frames

    def _move_confirmation_signature(self, change: BoardChange):
        return (
            change.kind,
            tuple(change.diff.added),
            tuple(change.diff.removed),
        )

    def _clear_pending_move_confirmation(self) -> None:
        self.pending_move_signature = None
        self.pending_move_frames = 0

    def _expected_next_color(self) -> int | None:
        if self.committed_board is None:
            return BLACK
        black_count = int(np.count_nonzero(self.committed_board == 1))
        white_count = int(np.count_nonzero(self.committed_board == 2))
        return BLACK if black_count == white_count else WHITE

    def _is_far_from_existing_stones(self, row: int, col: int) -> bool:
        if self.committed_board is None:
            return False
        occupied = np.argwhere(self.committed_board != 0)
        if occupied.size == 0:
            return False
        distances = np.max(np.abs(occupied - np.array([row, col])), axis=1)
        return bool(np.min(distances) > LEGAL_MOVE_NEIGHBOR_RADIUS)

    def _is_legal_multi_move_catchup(self, change: BoardChange) -> bool:
        if self.committed_board is None:
            return False
        if change.diff.removed:
            return False
        added = change.diff.added
        if not (2 <= len(added) <= MAX_LEGAL_CATCHUP_MOVES):
            return False
        if not self._added_colors_match_turn_order(added):
            return False
        return self._added_stones_are_near_game(added)

    def is_legal_catchup_change(self, change: BoardChange) -> bool:
        return self._is_legal_multi_move_catchup(change)

    def _is_large_additive_recovery_candidate(self, board: np.ndarray, change: BoardChange) -> bool:
        if self.committed_board is None:
            return False
        if change.kind != "board_changed_many":
            return False
        if change.diff.removed:
            return False
        added = change.diff.added
        if len(added) <= MAX_LEGAL_CATCHUP_MOVES:
            return False
        if not self._has_plausible_opening_counts(board):
            return False
        if not self._added_colors_match_turn_order(added):
            return False
        return self._added_stones_are_near_game(added)

    def _is_mixed_resync_recovery_candidate(self, board: np.ndarray, change: BoardChange) -> bool:
        if self.committed_board is None:
            return False
        if change.kind != "undo_detected":
            return False
        if not change.diff.added or not change.diff.removed:
            return False
        if not self._has_plausible_opening_counts(board):
            return False
        known_count = int(np.count_nonzero(board == BLACK) + np.count_nonzero(board == WHITE))
        if known_count > (board.size * 2) // 3:
            return False
        if not self._added_stones_are_near_game(change.diff.added):
            return False
        if not self._removed_stones_are_near_game(change.diff.removed):
            return False
        return True

    def _added_colors_match_turn_order(self, added: list[tuple[int, int, int]]) -> bool:
        expected = self._expected_next_color()
        if expected is None:
            return False
        expected_counts = {BLACK: 0, WHITE: 0}
        for index in range(len(added)):
            color = expected if index % 2 == 0 else self._opposite_color(expected)
            expected_counts[color] += 1
        actual_counts = {
            BLACK: sum(1 for _row, _col, stone in added if stone == BLACK),
            WHITE: sum(1 for _row, _col, stone in added if stone == WHITE),
        }
        return actual_counts == expected_counts

    def _added_stones_are_near_game(self, added: list[tuple[int, int, int]]) -> bool:
        anchors = [(int(row), int(col)) for row, col in np.argwhere(self.committed_board != 0)]
        if not anchors:
            return False

        added_points = [(row, col) for row, col, _stone in added]
        if not any(self._is_near_any(point, anchors) for point in added_points):
            return False

        all_points = anchors + added_points
        return all(self._is_near_any(point, [other for other in all_points if other != point]) for point in added_points)

    def _removed_stones_are_near_game(self, removed: list[tuple[int, int, int]]) -> bool:
        anchors = [(int(row), int(col)) for row, col in np.argwhere(self.committed_board != 0)]
        if not anchors:
            return False
        return all(self._is_near_any((row, col), anchors) for row, col, _stone in removed)

    def _is_near_any(self, point: tuple[int, int], anchors: list[tuple[int, int]]) -> bool:
        if not anchors:
            return False
        point_array = np.array(point)
        anchor_array = np.array(anchors)
        distances = np.max(np.abs(anchor_array - point_array), axis=1)
        return bool(np.min(distances) <= LEGAL_MOVE_NEIGHBOR_RADIUS)

    def _opposite_color(self, color: int) -> int:
        return WHITE if color == BLACK else BLACK

    def _recovery_requires_confirmation(self, change: BoardChange) -> bool:
        return not self.is_legal_catchup_change(change)

    def _recovery_signature(self, change: BoardChange):
        if not change.diff.added and not change.diff.removed:
            return None
        return (
            change.kind,
            tuple(change.diff.added),
            tuple(change.diff.removed),
        )
