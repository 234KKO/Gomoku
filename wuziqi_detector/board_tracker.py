from dataclasses import dataclass

import numpy as np

from .detector import UNKNOWN_STONE
from .game_logic import BLACK, WHITE, BoardChange, MoveHistory, classify_board_change, update_move_history

TRACKING_OK = "tracking_ok"
OCCLUDED = "occluded"

LEGAL_MOVE_NEIGHBOR_RADIUS = 4
DEFAULT_RELOCK_AFTER_OBSTRUCTED = 3
MAX_LEGAL_CATCHUP_MOVES = 4
MIN_NEW_GAME_PREVIOUS_STONES = 5
MAX_NEW_GAME_STONES = 2
NEW_GAME_CONFIRMATION_FRAMES = 2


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
    ):
        self.committed_board = committed_board.copy() if committed_board is not None else None
        self.move_history = list(move_history or [])
        self.relock_after_obstructed = max(1, relock_after_obstructed)
        self.obstructed_frames = 0
        self.state = TRACKING_OK
        self.recovery_signature = None
        self.recovery_frames = 0
        self.new_game_signature = None
        self.new_game_frames = 0

    def reset(self):
        self.committed_board = None
        self.move_history = []
        self.obstructed_frames = 0
        self.state = TRACKING_OK
        self.recovery_signature = None
        self.recovery_frames = 0
        self.new_game_signature = None
        self.new_game_frames = 0

    def observe(
        self,
        observed_board: np.ndarray,
        own_color: int,
        recommended_move: tuple[int, int] | None = None,
        confidence: np.ndarray | None = None,
    ) -> BoardTrackerUpdate:
        board = self._merge_unknown(observed_board)
        change = classify_board_change(self.committed_board, board, own_color, recommended_move)
        possible_new_game = self._possible_new_game_signature(board, change)
        if possible_new_game is not None:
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
                    board=self._fallback_board(board),
                    change=change,
                    state=self.state,
                    reason="possible_new_game",
                )

            initial_change = classify_board_change(None, board, own_color, recommended_move)
            self.obstructed_frames = 0
            self.state = TRACKING_OK
            self.recovery_signature = None
            self.recovery_frames = 0
            self.new_game_signature = None
            self.new_game_frames = 0
            self.move_history = update_move_history([], initial_change, board)
            self.committed_board = board.copy()
            return BoardTrackerUpdate(
                accepted=True,
                board=board.copy(),
                change=initial_change,
                state=self.state,
                reason="new_game",
            )

        self.new_game_signature = None
        self.new_game_frames = 0
        low_confidence, confidence_reason = self._confidence_rejection_reason(change, confidence)
        if low_confidence:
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

        obstructed, reason = self._obstruction_reason(change)
        if obstructed:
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

        if (
            self.state == OCCLUDED
            and self.committed_board is not None
            and self._recovery_requires_confirmation(change)
        ):
            signature = self._recovery_signature(change)
            if signature is not None:
                self.recovery_frames = self.recovery_frames + 1 if self.recovery_signature == signature else 1
                self.recovery_signature = signature
                if self.recovery_frames < 2:
                    return BoardTrackerUpdate(
                        accepted=False,
                        board=self._fallback_board(board),
                        change=change,
                        state=OCCLUDED,
                        reason="recovering_after_obstruction",
                    )
            else:
                self.recovery_signature = None
                self.recovery_frames = 0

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
        return False, ""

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
