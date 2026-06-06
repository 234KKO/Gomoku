import numpy as np
import time

from wuziqi_detector import game_logic as game_logic_module
from wuziqi_detector.game_logic import (
    BLACK,
    WHITE,
    board_diff,
    classify_board_change,
    choose_fallback_move,
    format_move,
    newest_move,
    opponent_color,
    tactical_recommendation,
    update_move_history,
    winning_moves,
)


def test_newest_move_finds_single_added_black_stone():
    previous = np.zeros((15, 15), dtype=np.uint8)
    current = previous.copy()
    current[7, 8] = BLACK

    assert newest_move(previous, current, BLACK) == (7, 8)


def test_newest_move_returns_none_when_multiple_black_stones_changed():
    previous = np.zeros((15, 15), dtype=np.uint8)
    current = previous.copy()
    current[7, 8] = BLACK
    current[8, 8] = BLACK

    assert newest_move(previous, current, BLACK) is None


def test_board_diff_reports_added_and_removed_stones():
    previous = np.zeros((15, 15), dtype=np.uint8)
    current = previous.copy()
    previous[1, 1] = WHITE
    current[7, 8] = BLACK

    diff = board_diff(previous, current)

    assert diff.added == [(7, 8, BLACK)]
    assert diff.removed == [(1, 1, WHITE)]


def test_classify_board_change_detects_initial_board():
    current = np.zeros((15, 15), dtype=np.uint8)

    change = classify_board_change(None, current, own_color=WHITE)

    assert change.kind == "initial"


def test_classify_board_change_detects_no_change():
    previous = np.zeros((15, 15), dtype=np.uint8)

    change = classify_board_change(previous, previous.copy(), own_color=WHITE)

    assert change.kind == "no_change"


def test_classify_board_change_detects_normal_opponent_move():
    previous = np.zeros((15, 15), dtype=np.uint8)
    current = previous.copy()
    current[7, 8] = BLACK

    change = classify_board_change(previous, current, own_color=WHITE)

    assert change.kind == "normal_opponent_move"
    assert change.move == (7, 8)


def test_classify_board_change_detects_own_move_confirmation():
    previous = np.zeros((15, 15), dtype=np.uint8)
    current = previous.copy()
    current[7, 8] = WHITE

    change = classify_board_change(previous, current, own_color=WHITE, recommended_move=(7, 8))

    assert change.kind == "own_move_confirmed"
    assert change.move == (7, 8)


def test_classify_board_change_detects_undo_when_stone_is_removed():
    previous = np.zeros((15, 15), dtype=np.uint8)
    previous[7, 8] = BLACK
    current = previous.copy()
    current[7, 8] = 0

    change = classify_board_change(previous, current, own_color=WHITE)

    assert change.kind == "undo_detected"
    assert change.move is None


def test_classify_board_change_detects_many_changes():
    previous = np.zeros((15, 15), dtype=np.uint8)
    current = previous.copy()
    current[7, 8] = BLACK
    current[8, 8] = BLACK

    change = classify_board_change(previous, current, own_color=WHITE)

    assert change.kind == "board_changed_many"


def test_update_move_history_appends_single_detected_move():
    previous = np.zeros((15, 15), dtype=np.uint8)
    current = previous.copy()
    current[7, 7] = BLACK
    change = classify_board_change(previous, current, own_color=WHITE)

    history = update_move_history([], change, current)

    assert history == [(7, 7, BLACK)]


def test_update_move_history_orders_two_same_frame_moves_by_turn():
    previous = np.zeros((15, 15), dtype=np.uint8)
    previous[7, 7] = BLACK
    previous[8, 8] = WHITE
    current = previous.copy()
    current[3, 9] = BLACK
    current[6, 11] = WHITE
    change = classify_board_change(previous, current, own_color=BLACK)

    history = update_move_history([(7, 7, BLACK), (8, 8, WHITE)], change, current)

    assert history == [
        (7, 7, BLACK),
        (8, 8, WHITE),
        (3, 9, BLACK),
        (6, 11, WHITE),
    ]


def test_update_move_history_removes_undone_stones():
    previous = np.zeros((15, 15), dtype=np.uint8)
    previous[7, 7] = BLACK
    previous[8, 8] = WHITE
    current = previous.copy()
    current[8, 8] = 0
    change = classify_board_change(previous, current, own_color=BLACK)

    history = update_move_history([(7, 7, BLACK), (8, 8, WHITE)], change, current)

    assert history == [(7, 7, BLACK)]


def test_choose_fallback_move_prefers_center_when_empty():
    board = np.zeros((15, 15), dtype=np.uint8)

    assert choose_fallback_move(board) == (7, 7)


def test_choose_fallback_move_blocks_open_four():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 5:9] = BLACK

    assert choose_fallback_move(board) in {(7, 4), (7, 9)}


def test_winning_moves_finds_both_ends_of_open_four():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7:11, 10] = BLACK

    assert set(winning_moves(board, BLACK)) == {(6, 10), (11, 10)}


def test_tactical_recommendation_takes_immediate_win_before_engine_move():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[3, 4:8] = WHITE

    recommendation = tactical_recommendation(board, engine_move=(7, 7), own_color=WHITE)

    assert recommendation.move in {(3, 3), (3, 8)}
    assert recommendation.status == "win_now"


def test_tactical_recommendation_forces_unique_block():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 5:9] = BLACK
    board[7, 4] = WHITE

    recommendation = tactical_recommendation(board, engine_move=(7, 7), own_color=WHITE)

    assert recommendation.move == (7, 9)
    assert recommendation.status == "forced_defense"


def test_tactical_recommendation_warns_when_opponent_has_two_winning_moves():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7:11, 10] = BLACK

    recommendation = tactical_recommendation(board, engine_move=(8, 12), own_color=WHITE)

    assert recommendation.move in {(6, 10), (11, 10)}
    assert recommendation.status == "cannot_defend_all"
    assert set(recommendation.urgent_moves) == {(6, 10), (11, 10)}


def test_tactical_recommendation_rejects_engine_move_that_allows_forcing_threat_chain():
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col in [
        (4, 6),
        (5, 7),
        (6, 2),
        (6, 3),
        (6, 4),
        (6, 5),
        (6, 8),
        (6, 9),
        (7, 4),
        (7, 7),
        (8, 2),
        (8, 6),
        (10, 2),
        (10, 3),
        (10, 5),
        (11, 7),
    ]:
        board[row, col] = BLACK
    for row, col in [
        (3, 5),
        (5, 9),
        (6, 1),
        (6, 6),
        (7, 3),
        (7, 5),
        (7, 6),
        (7, 9),
        (8, 3),
        (8, 4),
        (8, 5),
        (8, 7),
        (9, 3),
        (9, 4),
        (9, 5),
        (10, 6),
    ]:
        board[row, col] = WHITE

    recommendation = tactical_recommendation(board, engine_move=(9, 2), own_color=BLACK)

    assert recommendation.status == "threat_guard"
    assert recommendation.move in {(9, 6), (10, 1), (10, 4)}


def test_tactical_recommendation_rejects_blockable_win_that_loses_initiative():
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
        (8, 6, BLACK),
        (8, 5, WHITE),
        (9, 4, BLACK),
        (10, 4, WHITE),
        (9, 7, BLACK),
        (10, 7, WHITE),
        (9, 6, BLACK),
        (9, 8, WHITE),
        (11, 6, BLACK),
        (11, 5, WHITE),
        (10, 8, BLACK),
        (11, 9, WHITE),
        (5, 7, BLACK),
        (6, 7, WHITE),
        (5, 8, BLACK),
        (5, 9, WHITE),
        (6, 8, BLACK),
        (10, 9, WHITE),
        (7, 9, BLACK),
        (8, 10, WHITE),
        (4, 8, BLACK),
        (7, 8, WHITE),
        (4, 7, BLACK),
        (11, 10, WHITE),
        (8, 7, BLACK),
    ]:
        board[row, col] = stone

    recommendation = tactical_recommendation(board, engine_move=(12, 11), own_color=WHITE)

    assert recommendation.status == "threat_guard"
    assert recommendation.move != (12, 11)
    assert recommendation.engine_move == (12, 11)


def test_risk_reduction_scores_current_threat_endpoints_without_full_board_scan(monkeypatch):
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col in [
        (7, 5),
        (7, 6),
        (7, 7),
        (5, 10),
        (6, 10),
        (7, 10),
    ]:
        board[row, col] = BLACK

    calls = 0
    original_threat_moves = game_logic_module._threat_moves

    def counted_threat_moves(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_threat_moves(*args, **kwargs)

    monkeypatch.setattr(game_logic_module, "_threat_moves", counted_threat_moves)

    move = game_logic_module._choose_risk_reduction_move(board, WHITE)

    assert move in {(7, 4), (7, 8), (4, 10), (8, 10)}
    assert calls <= 12


def test_tactical_recommendation_keeps_engine_move_when_it_blocks_multi_threat():
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in [
        (7, 7, BLACK),
        (6, 7, WHITE),
        (5, 6, BLACK),
        (6, 6, WHITE),
        (6, 8, BLACK),
        (5, 8, WHITE),
        (7, 9, BLACK),
        (7, 6, WHITE),
        (4, 9, BLACK),
        (5, 9, WHITE),
        (5, 10, BLACK),
        (6, 11, WHITE),
        (8, 10, BLACK),
        (5, 7, WHITE),
        (7, 10, BLACK),
    ]:
        board[row, col] = stone

    recommendation = tactical_recommendation(board, engine_move=(6, 10), own_color=WHITE)

    assert recommendation.status == "threat_guard"
    assert recommendation.move == (6, 10)
    assert recommendation.urgent_moves == [(6, 10)]


def test_tactical_recommendation_does_not_replace_engine_move_with_forcing_loss_from_lost_game():
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in [
        (7, 7, BLACK),
        (6, 7, WHITE),
        (6, 6, BLACK),
        (7, 6, WHITE),
        (8, 5, BLACK),
        (8, 7, WHITE),
        (5, 5, BLACK),
        (4, 4, WHITE),
        (6, 5, BLACK),
        (7, 5, WHITE),
        (7, 4, BLACK),
        (6, 3, WHITE),
        (8, 3, BLACK),
        (9, 2, WHITE),
        (8, 4, BLACK),
        (8, 2, WHITE),
        (10, 4, BLACK),
        (6, 4, WHITE),
        (9, 5, BLACK),
        (8, 6, WHITE),
        (9, 7, BLACK),
    ]:
        board[row, col] = stone

    recommendation = tactical_recommendation(board, engine_move=(5, 3), own_color=WHITE)

    assert recommendation.status != "threat_guard" or recommendation.move != (8, 8)


def test_tactical_recommendation_uses_engine_move_when_threat_guard_deadline_expired():
    board = np.zeros((15, 15), dtype=np.uint8)

    recommendation = tactical_recommendation(
        board,
        engine_move=(7, 7),
        own_color=BLACK,
        deadline=time.perf_counter() - 0.1,
    )

    assert recommendation.status == "engine"
    assert recommendation.move == (7, 7)


def test_format_move_uses_one_based_human_coordinates():
    assert format_move((7, 8)) == "第8行 第9列"


def test_opponent_color_is_the_other_side():
    assert opponent_color(BLACK) == WHITE
    assert opponent_color(WHITE) == BLACK
