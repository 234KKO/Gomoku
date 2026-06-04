import numpy as np

from app import WuziqiDetectorApp, format_analysis_summary, format_move_sequence, screen_point_for_board_move
from wuziqi_detector.detector import BoardDetectionResult
from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK, WHITE


def test_format_move_sequence_uses_human_readable_board_coordinates():
    assert format_move_sequence([(8, 6), (9, 8)]) == "第9行 第7列 -> 第10行 第9列"


def test_format_analysis_summary_shows_eval_pv_and_candidates():
    analysis = EngineAnalysis(
        move=(8, 6),
        lines=[EngineLine(depth="21-30", eval_text="-380", pv=[(8, 6), (9, 8)])],
        candidates=[(8, 6), (6, 7)],
    )

    summary = format_analysis_summary(analysis)

    assert "评估：-380（深度 21-30）" in summary
    assert "主变：第9行 第7列 -> 第10行 第9列" in summary
    assert "候选：第9行 第7列  第7行 第8列" in summary


def test_cancel_recommendation_closes_running_engine_session():
    class DummyEngine:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = DummyEngine()
    app.pending_recommendation = ("pending",)
    app.recommendation_in_progress = True
    app.recommendation_request_id = 7
    app._persistent_engine = engine
    app._stop_thinking_progress = lambda *_args, **_kwargs: None

    app._cancel_recommendation()

    assert engine.closed is True
    assert app._persistent_engine is None
    assert app.pending_recommendation is None
    assert app.recommendation_in_progress is False
    assert app.recommendation_request_id == 8


def test_screen_point_for_board_move_maps_crop_intersection_to_screen_pixels():
    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[8, 6] = [50.4, 25.6]
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=np.zeros((15, 15), dtype=np.uint8),
    )

    assert screen_point_for_board_move(result, (8, 6), (200, 100, 600, 500)) == (250, 126)


def test_auto_play_clicks_once_for_finished_recommendation():
    class FakeVar:
        def get(self):
            return True

    class FakeStatus:
        def __init__(self):
            self.messages = []

        def get(self):
            return self.messages[-1] if self.messages else ""

        def set(self, value):
            self.messages.append(value)

    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[7, 7] = [20, 30]
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_enabled_var = FakeVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=np.zeros((15, 15), dtype=np.uint8),
    )
    app.status_var = FakeStatus()
    app._schedule_fast_redetect = lambda: None
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    result = {"request_id": 12, "move": (7, 7)}
    app._maybe_auto_play_recommendation(result)
    app._maybe_auto_play_recommendation(result)

    assert clicks == [(120, 230)]
    assert app.auto_played_request_id == 12


def test_auto_play_waits_for_own_move_confirmation_before_clicking_again():
    class FakeVar:
        def get(self):
            return True

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_enabled_var = FakeVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = (7, 7)
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=np.zeros((15, 15), dtype=np.uint8),
    )
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    app._maybe_auto_play_recommendation({"request_id": 13, "move": (8, 8)})

    assert clicks == []


def test_auto_play_clicks_existing_recommendation_when_enabled_after_finish():
    class FakeVar:
        def get(self):
            return True

    class FakeStatus:
        def __init__(self):
            self.messages = []

        def get(self):
            return self.messages[-1] if self.messages else ""

        def set(self, value):
            self.messages.append(value)

    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[6, 8] = [80, 40]
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_enabled_var = FakeVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=np.zeros((15, 15), dtype=np.uint8),
    )
    app.status_var = FakeStatus()
    app.recommended_move = (6, 8)
    app.recommendation_request_id = 21
    app.recommendation_in_progress = False
    app._schedule_fast_redetect = lambda: None
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    app.on_auto_play_changed()

    assert clicks == [(180, 240)]
    assert app.auto_played_request_id == 21


def test_compute_recommendation_passes_move_history_to_engine():
    class FakeEngine:
        def __init__(self):
            self.move_history = None

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.move_history = move_history
            return EngineAnalysis(move=(7, 9), lines=[], candidates=[])

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    board = np.zeros((15, 15), dtype=np.uint8)
    history = [(7, 7, BLACK), (8, 8, WHITE)]
    for row, col, stone in history:
        board[row, col] = stone

    app._compute_recommendation(
        board,
        BLACK,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=256),
        history,
    )

    assert engine.move_history == history
