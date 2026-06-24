import numpy as np

from wuziqi_detector.board_tracker import BoardTracker, TRACKING_OK, OCCLUDED
from wuziqi_detector.detector import UNKNOWN_STONE
from wuziqi_detector.game_logic import BLACK, WHITE


def test_tracker_commits_initial_board():
    tracker = BoardTracker()
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    update = tracker.observe(board, own_color=WHITE)

    assert update.accepted is True
    assert update.state == TRACKING_OK
    assert update.change.kind == "initial"
    assert np.array_equal(update.board, board)
    assert np.array_equal(tracker.committed_board, board)
    assert tracker.move_history == [(7, 7, BLACK)]


def test_tracker_freezes_committed_board_on_many_added_stones():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[0, 0] = BLACK
    observed[1, 1] = WHITE
    observed[2, 2] = BLACK

    update = tracker.observe(observed, own_color=BLACK)

    assert update.accepted is False
    assert update.state == OCCLUDED
    assert update.reason == "board_changed_many"
    assert np.array_equal(update.board, committed)
    assert np.array_equal(tracker.committed_board, committed)
    assert tracker.move_history == [(7, 7, BLACK)]


def test_tracker_accepts_legal_multi_move_catchup():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[6, 8] = WHITE
    observed[8, 8] = BLACK
    observed[8, 9] = WHITE

    update = tracker.observe(observed, own_color=BLACK)

    assert update.accepted is True
    assert update.state == TRACKING_OK
    assert update.change.kind == "board_changed_many"
    assert np.array_equal(update.board, observed)
    assert np.array_equal(tracker.committed_board, observed)
    assert tracker.move_history == [
        (7, 7, BLACK),
        (6, 8, WHITE),
        (8, 8, BLACK),
        (8, 9, WHITE),
    ]


def test_tracker_requests_relock_after_repeated_obstruction():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK)],
        relock_after_obstructed=2,
    )
    observed = np.ones((15, 15), dtype=np.uint8)

    first = tracker.observe(observed, own_color=BLACK)
    second = tracker.observe(observed, own_color=BLACK)

    assert first.relock_requested is False
    assert second.relock_requested is True
    assert np.array_equal(tracker.committed_board, committed)


def test_tracker_accepts_confirmed_new_game_after_many_stones_removed():
    committed = np.zeros((15, 15), dtype=np.uint8)
    history = [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (6, 8, BLACK),
        (8, 8, WHITE),
        (6, 7, BLACK),
        (8, 7, WHITE),
        (5, 7, BLACK),
        (9, 7, WHITE),
    ]
    for row, col, stone in history:
        committed[row, col] = stone
    tracker = BoardTracker(committed_board=committed, move_history=history)
    new_game = np.zeros((15, 15), dtype=np.uint8)
    new_game[7, 7] = BLACK
    new_game[8, 9] = WHITE

    first = tracker.observe(new_game, own_color=BLACK)

    assert first.accepted is False
    assert first.reason == "possible_new_game"
    assert np.array_equal(first.board, committed)
    assert np.array_equal(tracker.committed_board, committed)
    assert tracker.move_history == history

    confirmed = tracker.observe(new_game, own_color=BLACK)

    assert confirmed.accepted is True
    assert confirmed.reason == "new_game"
    assert confirmed.change.kind == "initial"
    assert np.array_equal(confirmed.board, new_game)
    assert np.array_equal(tracker.committed_board, new_game)
    assert tracker.move_history == [(7, 7, BLACK), (8, 9, WHITE)]


def test_tracker_recovers_with_confirmed_legal_move_after_obstruction():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    obstructed = committed.copy()
    obstructed[0, 0] = BLACK
    obstructed[1, 1] = WHITE
    tracker.observe(obstructed, own_color=BLACK)

    recovered = committed.copy()
    recovered[6, 8] = WHITE
    first_recovery = tracker.observe(recovered, own_color=BLACK)

    assert first_recovery.accepted is False
    assert first_recovery.state == OCCLUDED
    assert first_recovery.reason == "recovering_after_obstruction"
    assert np.array_equal(first_recovery.board, committed)
    assert np.array_equal(tracker.committed_board, committed)
    assert tracker.move_history == [(7, 7, BLACK)]

    confirmed_recovery = tracker.observe(recovered, own_color=BLACK)

    assert confirmed_recovery.accepted is True
    assert confirmed_recovery.state == TRACKING_OK
    assert confirmed_recovery.change.kind == "normal_opponent_move"
    assert confirmed_recovery.change.move == (6, 8)
    assert np.array_equal(tracker.committed_board, recovered)
    assert tracker.move_history == [(7, 7, BLACK), (6, 8, WHITE)]


def test_tracker_accepts_progressive_catchup_after_obstruction():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    committed[7, 8] = WHITE
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK), (7, 8, WHITE)],
    )
    obstructed = committed.copy()
    obstructed[0, 0] = BLACK
    obstructed[1, 1] = WHITE
    obstructed[2, 2] = BLACK
    tracker.observe(obstructed, own_color=BLACK)

    opponent_only = committed.copy()
    opponent_only[8, 11] = WHITE
    first = tracker.observe(opponent_only, own_color=BLACK)

    assert first.accepted is False
    assert first.reason == "unexpected_color"
    assert np.array_equal(tracker.committed_board, committed)

    own_and_opponent = committed.copy()
    own_and_opponent[7, 11] = BLACK
    own_and_opponent[8, 11] = WHITE
    accepted = tracker.observe(own_and_opponent, own_color=BLACK)

    assert accepted.accepted is True
    assert accepted.state == TRACKING_OK
    assert accepted.change.kind == "board_changed_many"
    assert accepted.change.move is None
    assert np.array_equal(tracker.committed_board, own_and_opponent)
    assert tracker.move_history == [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (7, 11, BLACK),
        (8, 11, WHITE),
    ]


def test_tracker_accepts_stable_large_additive_recovery_after_obstruction():
    committed = np.zeros((15, 15), dtype=np.uint8)
    history = [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (8, 8, BLACK),
    ]
    for row, col, stone in history:
        committed[row, col] = stone
    tracker = BoardTracker(
        committed_board=committed,
        move_history=history,
        relock_after_obstructed=2,
    )
    obstructed = committed.copy()
    obstructed[0, 0] = BLACK
    obstructed[0, 1] = WHITE
    obstructed[0, 2] = BLACK
    tracker.observe(obstructed, own_color=BLACK)
    tracker.observe(obstructed, own_color=BLACK)

    recovered = committed.copy()
    for row, col, stone in [
        (6, 8, WHITE),
        (8, 7, BLACK),
        (6, 7, WHITE),
        (9, 8, BLACK),
        (5, 8, WHITE),
        (9, 7, BLACK),
    ]:
        recovered[row, col] = stone

    first = tracker.observe(recovered, own_color=BLACK)

    assert first.accepted is False
    assert first.reason == "recovering_after_obstruction"
    assert np.array_equal(first.board, committed)
    assert np.array_equal(tracker.committed_board, committed)

    confirmed = tracker.observe(recovered, own_color=BLACK)

    assert confirmed.accepted is True
    assert confirmed.state == TRACKING_OK
    assert confirmed.change.kind == "board_changed_many"
    assert np.array_equal(confirmed.board, recovered)
    assert np.array_equal(tracker.committed_board, recovered)


def test_tracker_rejects_stable_large_recovery_with_implausible_counts():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[0, 0] = BLACK
    observed[1, 1] = WHITE
    observed[2, 2] = BLACK

    first = tracker.observe(observed, own_color=BLACK)
    second = tracker.observe(observed, own_color=BLACK)

    assert first.accepted is False
    assert second.accepted is False
    assert second.reason == "board_changed_many"
    assert np.array_equal(tracker.committed_board, committed)


def test_tracker_rejects_stable_large_additive_change_when_not_occluded():
    committed = np.zeros((15, 15), dtype=np.uint8)
    history = [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (8, 8, BLACK),
    ]
    for row, col, stone in history:
        committed[row, col] = stone
    tracker = BoardTracker(committed_board=committed, move_history=history)

    observed = committed.copy()
    for row, col, stone in [
        (6, 8, WHITE),
        (8, 7, BLACK),
        (6, 7, WHITE),
        (9, 8, BLACK),
        (5, 8, WHITE),
        (9, 7, BLACK),
    ]:
        observed[row, col] = stone

    first = tracker.observe(observed, own_color=BLACK)
    second = tracker.observe(observed, own_color=BLACK)

    assert first.accepted is False
    assert second.accepted is False
    assert second.reason == "board_changed_many"
    assert np.array_equal(tracker.committed_board, committed)


def test_tracker_accepts_stable_mixed_resync_after_relock():
    committed = np.zeros((15, 15), dtype=np.uint8)
    history = [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (8, 8, BLACK),
        (8, 5, WHITE),
        (8, 6, BLACK),
        (6, 8, WHITE),
        (6, 7, BLACK),
    ]
    for row, col, stone in history:
        committed[row, col] = stone
    tracker = BoardTracker(
        committed_board=committed,
        move_history=history,
        relock_after_obstructed=2,
    )
    obstructed = committed.copy()
    obstructed[0, 0] = BLACK
    obstructed[0, 1] = WHITE
    obstructed[0, 2] = BLACK
    tracker.observe(obstructed, own_color=BLACK)
    tracker.observe(obstructed, own_color=BLACK)

    recovered = committed.copy()
    recovered[8, 5] = 0
    recovered[8, 6] = 0
    recovered[8, 7] = WHITE
    recovered[9, 8] = BLACK

    first = tracker.observe(recovered, own_color=BLACK)

    assert first.accepted is False
    assert first.reason == "recovering_after_obstruction"
    assert np.array_equal(first.board, committed)
    assert np.array_equal(tracker.committed_board, committed)

    confirmed = tracker.observe(recovered, own_color=BLACK)

    assert confirmed.accepted is True
    assert confirmed.reason == "recovered_after_obstruction"
    assert confirmed.state == TRACKING_OK
    assert confirmed.change.kind == "undo_detected"
    assert np.array_equal(confirmed.board, recovered)
    assert np.array_equal(tracker.committed_board, recovered)


def test_tracker_rejects_stable_mixed_resync_when_not_relocked():
    committed = np.zeros((15, 15), dtype=np.uint8)
    history = [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (8, 8, BLACK),
        (8, 5, WHITE),
        (8, 6, BLACK),
        (6, 8, WHITE),
        (6, 7, BLACK),
    ]
    for row, col, stone in history:
        committed[row, col] = stone
    tracker = BoardTracker(committed_board=committed, move_history=history)

    observed = committed.copy()
    observed[8, 5] = 0
    observed[8, 6] = 0
    observed[8, 7] = WHITE
    observed[9, 8] = BLACK

    first = tracker.observe(observed, own_color=BLACK)
    second = tracker.observe(observed, own_color=BLACK)

    assert first.accepted is False
    assert second.accepted is False
    assert second.reason == "mixed_add_remove"
    assert np.array_equal(tracker.committed_board, committed)


def test_tracker_preserves_missing_white_stones_during_relock_recovery():
    committed = np.zeros((15, 15), dtype=np.uint8)
    history = [
        (7, 5, BLACK),
        (8, 5, WHITE),
        (7, 6, BLACK),
        (7, 7, WHITE),
        (6, 6, BLACK),
        (8, 6, WHITE),
        (8, 4, BLACK),
        (5, 7, WHITE),
        (9, 3, BLACK),
        (10, 2, WHITE),
        (9, 5, BLACK),
        (6, 7, WHITE),
    ]
    for row, col, stone in history:
        committed[row, col] = stone
    tracker = BoardTracker(
        committed_board=committed,
        move_history=history,
        relock_after_obstructed=2,
    )
    obstructed = committed.copy()
    obstructed[0, 0] = BLACK
    obstructed[0, 1] = WHITE
    obstructed[0, 2] = BLACK
    tracker.observe(obstructed, own_color=WHITE)
    tracker.observe(obstructed, own_color=WHITE)

    missing_white_read = committed.copy()
    missing_white_read[8, 5] = 0
    missing_white_read[8, 6] = 0
    missing_white_read[8, 7] = BLACK

    first = tracker.observe(missing_white_read, own_color=WHITE)
    second = tracker.observe(missing_white_read, own_color=WHITE)

    assert first.accepted is False
    assert first.reason == "recovering_after_obstruction"
    expected = committed.copy()
    expected[8, 7] = BLACK
    assert second.accepted is True
    assert second.reason == "recovered_after_obstruction"
    assert second.change.kind == "normal_opponent_move"
    assert second.change.move == (8, 7)
    assert np.array_equal(second.board, expected)
    assert np.array_equal(tracker.committed_board, expected)


def test_tracker_ignores_transient_recovered_move_after_obstruction():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    obstructed = committed.copy()
    obstructed[0, 0] = BLACK
    obstructed[1, 1] = WHITE
    tracker.observe(obstructed, own_color=BLACK)

    transient = committed.copy()
    transient[6, 8] = WHITE
    first_recovery = tracker.observe(transient, own_color=BLACK)

    assert first_recovery.accepted is False
    assert first_recovery.reason == "recovering_after_obstruction"
    assert np.array_equal(tracker.committed_board, committed)

    clear_frame = tracker.observe(committed, own_color=BLACK)

    assert clear_frame.accepted is True
    assert clear_frame.change.kind == "no_change"
    assert np.array_equal(tracker.committed_board, committed)
    assert tracker.move_history == [(7, 7, BLACK)]


def test_tracker_merges_unknown_points_from_committed_board():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[7, 7] = UNKNOWN_STONE

    update = tracker.observe(observed, own_color=WHITE)

    assert update.accepted is True
    assert update.change.kind == "no_change"
    assert update.board[7, 7] == BLACK
    assert np.array_equal(tracker.committed_board, committed)


def test_tracker_rejects_single_far_added_stone():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[0, 0] = WHITE

    update = tracker.observe(observed, own_color=BLACK)

    assert update.accepted is False
    assert update.reason == "far_added_stone"
    assert np.array_equal(tracker.committed_board, committed)


def test_tracker_rejects_low_confidence_added_stone():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[6, 8] = WHITE
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[6, 8] = 0.30

    update = tracker.observe(observed, own_color=BLACK, confidence=confidence)

    assert update.accepted is False
    assert update.reason == "low_confidence_added_stone"
    assert np.array_equal(update.board, committed)


def test_tracker_rejects_low_confidence_removed_stone():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    committed[7, 8] = WHITE
    committed[6, 8] = BLACK
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK)],
    )
    observed = committed.copy()
    observed[6, 8] = 0
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[6, 8] = 0.30

    update = tracker.observe(observed, own_color=BLACK, confidence=confidence)

    assert update.accepted is False
    assert update.reason == "low_confidence_removed_stone"
    assert np.array_equal(update.board, committed)
    assert np.array_equal(tracker.committed_board, committed)
    assert tracker.move_history == [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK)]


def test_tracker_treats_missing_committed_stone_as_transient_bad_frame():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    committed[7, 8] = WHITE
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK), (7, 8, WHITE)],
    )
    missing_white = committed.copy()
    missing_white[7, 8] = 0

    update = tracker.observe(missing_white, own_color=BLACK)

    assert update.accepted is False
    assert update.reason == "preserved_committed_stones"
    assert update.relock_requested is False
    assert update.state == TRACKING_OK
    assert update.change.kind == "no_change"
    assert np.array_equal(update.board, committed)
    assert np.array_equal(tracker.committed_board, committed)
    assert tracker.move_history == [(7, 7, BLACK), (7, 8, WHITE)]


def test_tracker_accepts_new_move_while_preserving_missing_committed_stone():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    committed[7, 8] = WHITE
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK), (7, 8, WHITE)],
    )
    observed = committed.copy()
    observed[7, 8] = 0
    observed[8, 8] = BLACK

    update = tracker.observe(observed, own_color=WHITE)

    expected = committed.copy()
    expected[8, 8] = BLACK
    assert update.accepted is True
    assert update.change.kind == "normal_opponent_move"
    assert update.change.move == (8, 8)
    assert np.array_equal(update.board, expected)
    assert np.array_equal(tracker.committed_board, expected)
    assert tracker.move_history == [(7, 7, BLACK), (7, 8, WHITE), (8, 8, BLACK)]


def test_tracker_accepts_high_confidence_added_stone():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(committed_board=committed, move_history=[(7, 7, BLACK)])
    observed = committed.copy()
    observed[6, 8] = WHITE
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[6, 8] = 0.95

    update = tracker.observe(observed, own_color=BLACK, confidence=confidence)

    assert update.accepted is True
    assert update.change.kind == "normal_opponent_move"


def test_tracker_can_require_stable_legal_move_before_commit():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK)],
        stable_move_frames=2,
    )
    observed = committed.copy()
    observed[6, 8] = WHITE

    first = tracker.observe(observed, own_color=BLACK)

    assert first.accepted is False
    assert first.reason == "pending_move_confirmation"
    assert np.array_equal(first.board, committed)
    assert np.array_equal(tracker.committed_board, committed)
    assert tracker.move_history == [(7, 7, BLACK)]

    confirmed = tracker.observe(observed, own_color=BLACK)

    assert confirmed.accepted is True
    assert confirmed.change.kind == "normal_opponent_move"
    assert confirmed.change.move == (6, 8)
    assert np.array_equal(tracker.committed_board, observed)
    assert tracker.move_history == [(7, 7, BLACK), (6, 8, WHITE)]


def test_tracker_drops_unstable_pending_move_when_view_recovers():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK)],
        stable_move_frames=2,
    )
    observed = committed.copy()
    observed[6, 8] = WHITE

    first = tracker.observe(observed, own_color=BLACK)
    clear = tracker.observe(committed, own_color=BLACK)

    assert first.accepted is False
    assert first.reason == "pending_move_confirmation"
    assert clear.accepted is True
    assert clear.change.kind == "no_change"
    assert np.array_equal(tracker.committed_board, committed)
    assert tracker.move_history == [(7, 7, BLACK)]


def test_tracker_does_not_freeze_candidate_when_neighboring_point_is_unknown():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK)],
        stable_move_frames=2,
    )
    observed = committed.copy()
    observed[6, 8] = WHITE
    observed[6, 9] = UNKNOWN_STONE
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[6, 9] = 0.0

    first = tracker.observe(observed, own_color=BLACK, confidence=confidence)
    second = tracker.observe(observed, own_color=BLACK, confidence=confidence)

    assert first.accepted is False
    assert first.reason == "pending_move_confirmation"
    assert second.accepted is True
    assert second.reason == ""
    expected = committed.copy()
    expected[6, 8] = WHITE
    assert np.array_equal(tracker.committed_board, expected)


def test_tracker_waits_for_pending_move_when_obstruction_clears_to_no_change():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    committed[7, 8] = WHITE
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK), (7, 8, WHITE)],
    )
    obstructed = committed.copy()
    obstructed[0, 0] = BLACK
    obstructed[1, 1] = WHITE
    tracker.observe(obstructed, own_color=BLACK, pending_move=(6, 8))

    clear_no_change = committed.copy()
    update = tracker.observe(clear_no_change, own_color=BLACK, pending_move=(6, 8))

    assert update.accepted is False
    assert update.reason == "waiting_pending_move"
    assert update.state == OCCLUDED
    assert np.array_equal(tracker.committed_board, committed)


def test_tracker_accepts_pending_move_when_it_appears_after_obstruction():
    committed = np.zeros((15, 15), dtype=np.uint8)
    committed[7, 7] = BLACK
    committed[7, 8] = WHITE
    tracker = BoardTracker(
        committed_board=committed,
        move_history=[(7, 7, BLACK), (7, 8, WHITE)],
        stable_move_frames=2,
    )
    obstructed = committed.copy()
    obstructed[0, 0] = BLACK
    obstructed[1, 1] = WHITE
    tracker.observe(obstructed, own_color=BLACK, pending_move=(6, 8))

    recovered = committed.copy()
    recovered[6, 8] = BLACK
    update = tracker.observe(recovered, own_color=BLACK, pending_move=(6, 8))

    assert update.accepted is True
    assert update.change.kind == "own_move_confirmed"
    assert update.change.move == (6, 8)
    assert np.array_equal(tracker.committed_board, recovered)
    assert tracker.move_history == [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK)]
