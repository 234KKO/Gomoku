import numpy as np

from wuziqi_detector.game_logic import BLACK, WHITE, BoardChange, BoardDiff
from types import SimpleNamespace

from wuziqi_detector.services.sync.board_sync import (
    BoardSyncDecision,
    decide_thinking_board_observation,
    expected_next_color,
    is_missed_own_move_then_opponent_reply,
    is_stable_eligible_thinking_change,
    thinking_change_signature,
)


def test_board_sync_decision_can_hold_accept_result():
    decision = BoardSyncDecision.accept(reason="normal_move", move=(7, 7), should_cancel_recommendation=True)

    assert decision.accepted is True
    assert decision.reason == "normal_move"
    assert decision.move == (7, 7)
    assert decision.should_cancel_recommendation is True


def test_board_sync_decision_can_hold_wait_result():
    decision = BoardSyncDecision.wait(reason="waiting_pending_move")

    assert decision.accepted is False
    assert decision.reason == "waiting_pending_move"
    assert decision.should_cancel_recommendation is False


def test_expected_next_color_starts_with_black():
    assert expected_next_color(None) == BLACK
    assert expected_next_color(np.zeros((15, 15), dtype=np.uint8)) == BLACK


def test_expected_next_color_after_single_black_is_white():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    assert expected_next_color(board) == WHITE


def test_thinking_change_signature_is_stable_for_same_board_and_change():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    change = BoardChange(
        kind="normal_opponent_move",
        move=(7, 7),
        diff=BoardDiff(added=[(7, 7, BLACK)], removed=[]),
    )

    assert thinking_change_signature(board, change) == thinking_change_signature(board.copy(), change)


def test_stable_eligible_thinking_change_rejects_removed_stones():
    board = np.zeros((15, 15), dtype=np.uint8)
    change = BoardChange(
        kind="undo_detected",
        move=None,
        diff=BoardDiff(added=[], removed=[(7, 7, BLACK)]),
    )

    assert is_stable_eligible_thinking_change(change, board, BLACK, previous_board=None) is False


def test_missed_own_move_then_opponent_reply_requires_one_each():
    change = BoardChange(
        kind="normal_opponent_move",
        move=(8, 8),
        diff=BoardDiff(added=[(7, 7, BLACK), (8, 8, WHITE)], removed=[]),
    )

    assert is_missed_own_move_then_opponent_reply(change, BLACK) is True


def test_decide_thinking_board_observation_matches_thinking_snapshot():
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = BLACK

    decision, candidate = decide_thinking_board_observation(
        stones=stones,
        thinking_snapshot=stones.copy(),
        tracker_update=None,
        stable_candidate=None,
        own_color=WHITE,
        previous_board=None,
    )

    assert decision.accepted is False
    assert decision.reason == "matches_thinking_snapshot"
    assert candidate is None


def test_decide_thinking_board_observation_waits_on_rejected_tracker_update():
    board = np.zeros((15, 15), dtype=np.uint8)
    change = BoardChange(kind="no_change", move=None, diff=BoardDiff(added=[], removed=[]))
    tracker_update = SimpleNamespace(
        accepted=False,
        board=board,
        change=change,
        reason="waiting_pending_move",
        relock_requested=False,
    )

    decision, candidate = decide_thinking_board_observation(
        stones=board,
        thinking_snapshot=None,
        tracker_update=tracker_update,
        stable_candidate=("old", 2),
        own_color=BLACK,
        previous_board=None,
    )

    assert decision.accepted is False
    assert decision.reason == "waiting_pending_move"
    assert decision.should_retry_pending_auto_play is True
    assert candidate is None


def test_decide_thinking_board_observation_accepts_stable_legal_change():
    previous_board = np.zeros((15, 15), dtype=np.uint8)
    previous_board[7, 7] = BLACK
    board = previous_board.copy()
    board[7, 8] = WHITE
    change = BoardChange(
        kind="normal_opponent_move",
        move=(7, 8),
        diff=BoardDiff(added=[(7, 8, WHITE)], removed=[]),
    )
    tracker_update = SimpleNamespace(
        accepted=True,
        board=board,
        change=change,
        reason="",
        relock_requested=False,
    )

    first_decision, first_candidate = decide_thinking_board_observation(
        stones=board,
        thinking_snapshot=None,
        tracker_update=tracker_update,
        stable_candidate=None,
        own_color=BLACK,
        previous_board=previous_board,
        required_stable_frames=2,
    )
    second_decision, second_candidate = decide_thinking_board_observation(
        stones=board,
        thinking_snapshot=None,
        tracker_update=tracker_update,
        stable_candidate=first_candidate,
        own_color=BLACK,
        previous_board=previous_board,
        required_stable_frames=2,
    )

    assert first_decision.accepted is False
    assert first_decision.reason == "waiting_stable_thinking_change"
    assert second_decision.accepted is True
    assert second_decision.reason == "stable_thinking_change"
    assert second_decision.move == (7, 8)
    assert second_candidate is None
