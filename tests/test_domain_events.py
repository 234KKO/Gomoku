import numpy as np

from wuziqi_detector.application.effects import CaptureRegion, ClickBoardPoint, StartEngineAnalysis
from wuziqi_detector.domain.events import (
    AutoPlayRequested,
    BoardSyncChanged,
    RecommendationFinished,
)
from wuziqi_detector.domain.model import BoardSnapshot, RecommendationResult
from wuziqi_detector.engine import EngineSettings
from wuziqi_detector.game_logic import BLACK


def test_recommendation_finished_wraps_result_and_request_id():
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")
    event = RecommendationFinished(request_id=5, result=result)

    assert event.request_id == 5
    assert event.result.move == (7, 7)


def test_board_sync_changed_records_before_and_after_snapshots():
    before = BoardSnapshot.from_board(np.zeros((15, 15), dtype=np.uint8))
    after_board = np.zeros((15, 15), dtype=np.uint8)
    after_board[7, 7] = BLACK
    after = BoardSnapshot.from_board(after_board, [(7, 7, BLACK)])

    event = BoardSyncChanged(previous=before, current=after, reason="normal_move")

    assert event.reason == "normal_move"
    assert event.current.move_history == ((7, 7, BLACK),)


def test_effect_models_hold_side_effect_requests_without_executing_them():
    board = np.zeros((15, 15), dtype=np.uint8)
    analysis = StartEngineAnalysis(
        request_id=9,
        board=board,
        own_color=BLACK,
        settings=EngineSettings(thread_num=2, hash_mb=64),
        move_history=((7, 7, BLACK),),
        engine_path="Rapfi-engine/pbrain-rapfi.exe",
    )
    board[7, 7] = BLACK
    click = ClickBoardPoint(move=(7, 7), screen_point=(100, 200), click_mode="single")

    assert analysis.request_id == 9
    assert analysis.board[7, 7] == 0
    assert analysis.move_history == ((7, 7, BLACK),)
    assert click.screen_point == (100, 200)


def test_effect_models_accept_optional_engine_path_and_typed_capture_region():
    analysis = StartEngineAnalysis(
        request_id=9,
        board=np.zeros((15, 15), dtype=np.uint8),
        own_color=BLACK,
        settings=EngineSettings(),
        move_history=(),
        engine_path=None,
    )
    capture = CaptureRegion(rect=(1, 2, 3, 4))

    assert analysis.engine_path is None
    assert analysis.board.flags.writeable is False
    assert capture.rect == (1, 2, 3, 4)


def test_auto_play_requested_keeps_move_and_request_id():
    event = AutoPlayRequested(request_id=12, move=(6, 8), reason="finished_recommendation")

    assert event.move == (6, 8)
    assert event.reason == "finished_recommendation"
