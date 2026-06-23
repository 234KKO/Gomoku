import numpy as np

from wuziqi_detector.domain.model import AutoPlayState, RecommendationResult
from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.services.auto_play.policy import AutoPlayPolicy


def test_policy_skips_when_disabled():
    policy = AutoPlayPolicy(enabled=False)
    board = np.zeros((15, 15), dtype=np.uint8)
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    decision = policy.decide(board=board, own_color=BLACK, result=result, state=AutoPlayState(), request_id=1)

    assert decision.should_click is False
    assert decision.reason == "disabled"


def test_policy_skips_when_recommendation_has_no_move():
    policy = AutoPlayPolicy(enabled=True)
    board = np.zeros((15, 15), dtype=np.uint8)
    result = RecommendationResult(move=None, source="none", status="fallback")

    decision = policy.decide(board=board, own_color=BLACK, result=result, state=AutoPlayState(), request_id=1)

    assert decision.should_click is False
    assert decision.reason == "no_move"


def test_policy_clicks_when_enabled_and_point_is_empty():
    policy = AutoPlayPolicy(enabled=True)
    board = np.zeros((15, 15), dtype=np.uint8)
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    decision = policy.decide(board=board, own_color=BLACK, result=result, state=AutoPlayState(), request_id=2)

    assert decision.should_click is True
    assert decision.move == (7, 7)
    assert decision.next_state.pending_move == (7, 7)
    assert decision.next_state.played_request_id == 2


def test_policy_skips_when_move_is_occupied():
    policy = AutoPlayPolicy(enabled=True)
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = WHITE
    result = RecommendationResult(move=(7, 7), source="engine", status="engine")

    decision = policy.decide(board=board, own_color=BLACK, result=result, state=AutoPlayState(), request_id=2)

    assert decision.should_click is False
    assert decision.reason == "occupied"
