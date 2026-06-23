import numpy as np

from wuziqi_detector.application.state import ApplicationState, BoardState, CaptureState, RecommendationState
from wuziqi_detector.application.view_state import UiViewState
from wuziqi_detector.domain.model import AutoPlayState, BoardSnapshot, RecommendationResult, ThinkingState
from wuziqi_detector.game_logic import BLACK


def test_application_state_defaults_are_empty_and_safe():
    state = ApplicationState.initial()

    assert state.board.current is None
    assert state.board.move_history == ()
    assert state.recommendation.in_progress is False
    assert state.auto_play.pending_move is None


def test_application_state_records_board_snapshot():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    snapshot = BoardSnapshot.from_board(board, [(7, 7, BLACK)])
    recommendation = RecommendationState(in_progress=True, request_id=3)
    thinking = ThinkingState(in_progress=True, request_id=3)
    auto_play = AutoPlayState(pending_move=(6, 6), played_request_id=2)
    capture = CaptureState(tracked_region_rect=(1, 2, 3, 4))
    initial = ApplicationState(
        board=BoardState(),
        recommendation=recommendation,
        thinking=thinking,
        auto_play=auto_play,
        capture=capture,
    )

    state = initial.with_board(snapshot)

    assert state.board.current is not None
    assert state.board.current.board[7, 7] == BLACK
    assert state.board.move_history == ((7, 7, BLACK),)
    assert state.recommendation == recommendation
    assert state.thinking == thinking
    assert state.auto_play == auto_play
    assert state.capture == capture


def test_recommendation_state_discards_stale_result():
    current = RecommendationState(in_progress=True, request_id=3)
    stale = RecommendationResult(move=(7, 7), source="engine", status="engine")

    assert current.accept_result(request_id=2, result=stale) == current


def test_recommendation_state_accepts_current_result():
    current = RecommendationState(in_progress=True, request_id=3)
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    accepted = current.accept_result(request_id=3, result=result)

    assert accepted.in_progress is False
    assert accepted.result == result


def test_recommendation_state_ignores_duplicate_finished_result():
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")
    current = RecommendationState(in_progress=False, request_id=3, result=result)

    assert current.accept_result(request_id=3, result=result) is current


def test_capture_state_normalizes_rectangles():
    state = CaptureState(
        tracked_region_rect=[1, 2, 3, 4],
        tracked_region_logical_size=[800, 600],
        last_capture_scaled_rect=[5, 6, 7, 8],
    )

    assert state.tracked_region_rect == (1, 2, 3, 4)
    assert state.tracked_region_logical_size == (800, 600)
    assert state.last_capture_scaled_rect == (5, 6, 7, 8)


def test_ui_view_state_is_display_only():
    view = UiViewState(status_text="检测成功", recommendation_text="第8行 第8列", busy=True)

    assert view.status_text == "检测成功"
    assert view.busy is True
