import numpy as np
import pytest

from wuziqi_detector.application.commands import (
    AcceptRecommendationCommand,
    ObserveBoardCommand,
    StartRecommendationCommand,
)
from wuziqi_detector.application.kernel import ApplicationKernel
from wuziqi_detector.domain.model import DetectionSnapshot, RecommendationResult
from wuziqi_detector.game_logic import BLACK


def test_kernel_starts_recommendation_and_emits_event():
    kernel = ApplicationKernel.initial()

    update = kernel.handle(StartRecommendationCommand(reason="own_turn"))

    assert kernel.state.recommendation.in_progress is True
    assert kernel.state.recommendation.request_id == 1
    assert update.events[0].request_id == 1
    assert update.events[0].reason == "own_turn"


def test_kernel_discards_stale_recommendation_result():
    kernel = ApplicationKernel.initial()
    kernel.handle(StartRecommendationCommand(reason="own_turn"))
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    update = kernel.handle(AcceptRecommendationCommand(request_id=0, result=result))

    assert kernel.state.recommendation.in_progress is True
    assert kernel.state.recommendation.result is None
    assert update.events == ()


def test_kernel_accepts_current_recommendation_result():
    kernel = ApplicationKernel.initial()
    kernel.handle(StartRecommendationCommand(reason="own_turn"))
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    update = kernel.handle(AcceptRecommendationCommand(request_id=1, result=result))

    assert kernel.state.recommendation.in_progress is False
    assert kernel.state.recommendation.result == result
    assert update.events[0].request_id == 1


def test_kernel_ignores_duplicate_recommendation_result():
    kernel = ApplicationKernel.initial()
    kernel.handle(StartRecommendationCommand(reason="own_turn"))
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")
    kernel.handle(AcceptRecommendationCommand(request_id=1, result=result))

    update = kernel.handle(AcceptRecommendationCommand(request_id=1, result=result))

    assert kernel.state.recommendation.result == result
    assert update.events == ()


def test_kernel_observe_board_updates_board_state():
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = BLACK
    snapshot = DetectionSnapshot.from_observation(
        found=True,
        stones=stones,
        confidence=None,
        unknown_mask=None,
        method="fake",
    )
    kernel = ApplicationKernel.initial()

    update = kernel.handle(ObserveBoardCommand(snapshot=snapshot, own_color=BLACK))

    assert kernel.state.board.current is not None
    assert kernel.state.board.current.board[7, 7] == BLACK
    assert update.view.status_text == "检测成功"


def test_kernel_observe_board_without_stones_reports_not_found_event():
    snapshot = DetectionSnapshot.from_observation(
        found=True,
        stones=None,
        confidence=None,
        unknown_mask=None,
        method="fake",
    )
    kernel = ApplicationKernel.initial()

    update = kernel.handle(ObserveBoardCommand(snapshot=snapshot, own_color=BLACK))

    assert kernel.state.board.current is None
    assert update.view.status_text == "未检测到完整 15x15 棋盘"
    assert update.events[0].found is False


def test_kernel_rejects_unsupported_command():
    kernel = ApplicationKernel.initial()

    with pytest.raises(TypeError):
        kernel.handle(object())
