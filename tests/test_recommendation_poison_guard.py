import time

import numpy as np

from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import WHITE
from wuziqi_detector.services.recommendation.poison_guard import select_non_poisoned_engine_move


def test_select_non_poisoned_engine_move_keeps_safe_engine_move():
    board = np.zeros((15, 15), dtype=np.uint8)

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(move=(6, 6), lines=[EngineLine(depth="1", eval_text="0", pv=[])], candidates=[])

    move = select_non_poisoned_engine_move(
        board,
        WHITE,
        FakeEngine(),
        EngineSettings(),
        (7, 7),
        [(7, 7)],
        [],
        time.perf_counter() + 10,
        match_time_used_ms=0,
        two_ply_candidate_result=lambda *args, **kwargs: (None, 12),
    )

    assert move == (7, 7)


def test_select_non_poisoned_engine_move_keeps_longest_survival_candidate():
    board = np.zeros((15, 15), dtype=np.uint8)

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(move=(6, 6), lines=[EngineLine(depth="1", eval_text="+M3", pv=[])], candidates=[])

    move = select_non_poisoned_engine_move(
        board,
        WHITE,
        FakeEngine(),
        EngineSettings(),
        (7, 7),
        [(7, 7)],
        [],
        time.perf_counter() + 10,
        match_time_used_ms=0,
        allow_expanded_poison_check=False,
    )

    assert move == (7, 7)
