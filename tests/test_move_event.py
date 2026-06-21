import numpy as np

from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.move_event import detect_fast_move_event


def test_detects_single_expected_added_stone_as_fast_event():
    previous = np.zeros((15, 15), dtype=np.uint8)
    previous[7, 7] = BLACK
    observed = previous.copy()
    observed[6, 8] = WHITE
    confidence = np.ones((15, 15), dtype=np.float32)

    event = detect_fast_move_event(previous, observed, own_color=BLACK, confidence=confidence)

    assert event is not None
    assert event.change.kind == "normal_opponent_move"
    assert event.change.move == (6, 8)
    assert np.array_equal(event.board, observed)


def test_rejects_fast_event_when_added_color_is_not_expected_turn():
    previous = np.zeros((15, 15), dtype=np.uint8)
    previous[7, 7] = BLACK
    observed = previous.copy()
    observed[6, 8] = BLACK

    event = detect_fast_move_event(previous, observed, own_color=WHITE)

    assert event is None


def test_rejects_fast_event_without_confidence():
    previous = np.zeros((15, 15), dtype=np.uint8)
    previous[7, 7] = BLACK
    observed = previous.copy()
    observed[6, 8] = WHITE

    event = detect_fast_move_event(previous, observed, own_color=BLACK)

    assert event is None


def test_rejects_fast_event_with_low_candidate_confidence():
    previous = np.zeros((15, 15), dtype=np.uint8)
    previous[7, 7] = BLACK
    observed = previous.copy()
    observed[6, 8] = WHITE
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[6, 8] = 0.50

    event = detect_fast_move_event(previous, observed, own_color=BLACK, confidence=confidence)

    assert event is None


def test_rejects_fast_event_when_neighbor_point_is_unknown():
    previous = np.zeros((15, 15), dtype=np.uint8)
    previous[7, 7] = BLACK
    observed = previous.copy()
    observed[6, 8] = WHITE
    observed[6, 9] = 3

    event = detect_fast_move_event(previous, observed, own_color=BLACK)

    assert event is None
