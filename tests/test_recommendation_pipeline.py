import numpy as np

from wuziqi_detector.game_logic import BLACK, WHITE, TacticalRecommendation
from wuziqi_detector.engine import EngineAnalysis, EngineSettings
from wuziqi_detector.opening_book import code_to_move
from wuziqi_detector.services.recommendation.pipeline import RecommendationContext, RecommendationThinkMode, compute_recommendation


def test_compute_recommendation_uses_center_for_empty_black_board_without_engine():
    board = np.zeros((15, 15), dtype=np.uint8)
    context = RecommendationContext(
        board=board,
        own_color=BLACK,
        engine_path=None,
        settings=EngineSettings(),
        move_history=(),
        engine_factory=lambda _path: None,
        match_time_used_ms=0,
    )

    result = compute_recommendation(context)

    assert result.move == (7, 7)
    assert result.status == "opening_center"


def test_compute_recommendation_uses_opening_book_when_enabled():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    move_history = [(7, 7, BLACK), (6, 8, WHITE)]
    expected_move = code_to_move("g8")

    context = RecommendationContext(
        board=board,
        own_color=WHITE,
        engine_path=None,
        settings=EngineSettings(),
        move_history=move_history,
        engine_factory=lambda _path: None,
        match_time_used_ms=0,
        think_mode=RecommendationThinkMode(poison_style="adaptive"),
        opening_book_move=lambda _board, _own_color, _move_history: expected_move,
        recommendation_source_text=lambda status, _engine_source: f"src:{status}",
    )

    result = compute_recommendation(context)

    assert result.move == expected_move
    assert result.status == "opening_book"
    assert result.source == "src:opening_book"


def test_compute_recommendation_uses_engine_fallback_when_book_absent():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(move=(7, 8), lines=[], candidates=[(7, 8)])

    context = RecommendationContext(
        board=board,
        own_color=WHITE,
        engine_path="engine.exe",
        settings=EngineSettings(),
        move_history=[(7, 7, BLACK)],
        engine_factory=lambda _path: FakeEngine(),
        match_time_used_ms=0,
        think_mode=RecommendationThinkMode(poison_style="none"),
        tactical_recommendation=lambda _board, engine_move, _own_color, _deadline: TacticalRecommendation(
            move=engine_move,
            status="engine",
            urgent_moves=[],
            engine_move=engine_move,
        ),
    )

    result = compute_recommendation(context)

    assert result.move == (7, 8)
    assert result.status == "engine"
