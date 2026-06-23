from typing import get_type_hints

import numpy as np
import pytest

from wuziqi_detector.domain.model import (
    AutoPlayState,
    BoardSnapshot,
    DetectionSnapshot,
    Move,
    RecommendationResult,
)
from wuziqi_detector.game_logic import BLACK, WHITE


def test_board_snapshot_copies_board_and_freezes_history():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    snapshot = BoardSnapshot.from_board(board, move_history=[(7, 7, BLACK)])
    board[7, 7] = WHITE

    assert snapshot.board[7, 7] == BLACK
    assert snapshot.move_history == ((7, 7, BLACK),)


def test_board_snapshot_arrays_are_read_only():
    board = np.zeros((15, 15), dtype=np.uint8)
    snapshot = BoardSnapshot(board=board)
    board[0, 0] = WHITE

    assert snapshot.board.flags.writeable is False
    assert snapshot.board[0, 0] == 0
    with pytest.raises(ValueError):
        snapshot.board[0, 0] = BLACK


def test_detection_snapshot_copies_optional_arrays():
    stones = np.zeros((15, 15), dtype=np.uint8)
    confidence = np.ones((15, 15), dtype=np.float32)
    unknown_mask = np.zeros((15, 15), dtype=bool)
    unknown_mask[1, 1] = True

    snapshot = DetectionSnapshot.from_observation(
        found=True,
        stones=stones,
        confidence=confidence,
        unknown_mask=unknown_mask,
        method="test",
    )
    stones[0, 0] = BLACK
    confidence[0, 0] = 0.0
    unknown_mask[1, 1] = False

    assert snapshot.stones[0, 0] == 0
    assert snapshot.confidence[0, 0] == 1.0
    assert snapshot.unknown_mask[1, 1] is np.True_
    assert snapshot.method == "test"


def test_detection_snapshot_arrays_are_read_only():
    stones = np.zeros((15, 15), dtype=np.uint8)
    confidence = np.ones((15, 15), dtype=np.float32)
    unknown_mask = np.zeros((15, 15), dtype=bool)
    snapshot = DetectionSnapshot.from_observation(
        found=True,
        stones=stones,
        confidence=confidence,
        unknown_mask=unknown_mask,
        method="test",
    )
    constructed = DetectionSnapshot(
        found=True,
        stones=stones,
        confidence=confidence,
        unknown_mask=unknown_mask,
        method="test",
    )
    stones[0, 0] = BLACK
    confidence[0, 0] = 0.0
    unknown_mask[0, 0] = True

    assert snapshot.stones.flags.writeable is False
    assert snapshot.confidence.flags.writeable is False
    assert snapshot.unknown_mask.flags.writeable is False
    assert constructed.stones.flags.writeable is False
    assert constructed.confidence.flags.writeable is False
    assert constructed.unknown_mask.flags.writeable is False
    assert constructed.stones[0, 0] == 0
    assert constructed.confidence[0, 0] == 1.0
    assert constructed.unknown_mask[0, 0] is np.False_
    with pytest.raises(ValueError):
        snapshot.stones[0, 0] = BLACK


def test_recommendation_result_uses_tuple_collections():
    result = RecommendationResult(
        move=Move(7, 7),
        source="engine",
        status="engine",
        urgent_moves=[(7, 8)],
        engine_move=(7, 7),
        candidates=[(7, 7), (8, 8)],
        analysis=None,
    )

    assert result.urgent_moves == ((7, 8),)
    assert result.candidates == ((7, 7), (8, 8))


def test_auto_play_state_records_pending_move_and_request():
    state = AutoPlayState(pending_move=(6, 6), played_request_id=3)

    assert state.pending_move == (6, 6)
    assert state.played_request_id == 3


def test_domain_model_type_hints_are_runtime_resolvable():
    board_hints = get_type_hints(BoardSnapshot.from_board)
    recommendation_hints = get_type_hints(RecommendationResult)

    assert "move_history" in board_hints
    assert "analysis" in recommendation_hints
