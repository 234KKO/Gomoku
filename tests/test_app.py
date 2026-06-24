from unittest.mock import patch
import time

import app as app_module
import numpy as np

from app import WuziqiDetectorApp, format_analysis_summary, format_move_sequence, screen_point_for_board_move
from wuziqi_detector.application.commands import StartRecommendationCommand
from wuziqi_detector.adapters import win32_input
from wuziqi_detector.board_tracker import BoardTracker
from wuziqi_detector.detector import BoardDetectionResult
from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK, EMPTY, WHITE, TacticalRecommendation
from wuziqi_detector.opening_book import AntiBookEntry, BookEntry, OpeningBook, code_to_move, sequence_to_moves
from wuziqi_detector.vision.manual_quad import load_board_quad
from wuziqi_detector.vision.profile import get_board_profile
from wuziqi_detector.vision.observation import BoardObservation


def _history_from_sequence(sequence):
    return [
        (row, col, BLACK if index % 2 == 0 else WHITE)
        for index, (row, col) in enumerate(sequence_to_moves(sequence))
    ]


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


def test_ui_view_model_exports_format_helpers():
    from wuziqi_detector.ui.view_model import format_analysis_summary, format_move_sequence

    assert format_move_sequence([(8, 6), (9, 8)]) == "第9行 第7列 -> 第10行 第9列"
    assert format_analysis_summary(None) == ""


def test_settings_dialog_module_exports_open_function():
    from wuziqi_detector.ui.settings_dialog import open_settings_dialog

    assert callable(open_settings_dialog)


def test_overlay_module_exports_overlay_classes():
    from wuziqi_detector.ui.overlays import BoardQuadCalibrationOverlay, ScreenSelectionOverlay

    assert ScreenSelectionOverlay.__name__ == "ScreenSelectionOverlay"
    assert BoardQuadCalibrationOverlay.__name__ == "BoardQuadCalibrationOverlay"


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


def test_cancel_recommendation_clears_visual_trust_and_held_result():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.pending_recommendation = ("pending",)
    app.thinking_board_change_candidate = ("candidate", 1)
    app.thinking_visual_untrusted = True
    app.thinking_untrusted_reason = "waiting_pending_move"
    app.pending_finished_recommendation = {"request_id": 7}
    app.thinking_board_snapshot = np.zeros((15, 15), dtype=np.uint8)
    app.recommendation_in_progress = False
    app._persistent_engine = None

    app._cancel_recommendation()

    assert app.pending_recommendation is None
    assert app.thinking_board_change_candidate is None
    assert app.thinking_visual_untrusted is False
    assert app.thinking_untrusted_reason is None
    assert app.pending_finished_recommendation is None
    assert app.thinking_board_snapshot is None


def test_app_initializes_thinking_visual_trust_state():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)

    app._init_thinking_visual_trust_state()

    assert app.thinking_visual_untrusted is False
    assert app.thinking_untrusted_reason is None
    assert app.pending_finished_recommendation is None
    assert app.thinking_board_snapshot is None


def test_app_can_initialize_application_kernel_without_tk_runtime():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)

    app._init_application_kernel()

    assert app.application_kernel.state.board.current is None
    assert app.application_kernel.state.recommendation.in_progress is False


def test_start_recommendation_resets_visual_trust_and_snapshots_board():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    app.recommendation_in_progress = False
    app.recommendation_request_id = 4
    app.engine_path = None
    app.recommendation_results = None
    app.thinking_visual_untrusted = True
    app.thinking_untrusted_reason = "low_confidence_added_stone"
    app.pending_finished_recommendation = {"request_id": 4, "move": (8, 8)}
    app.thinking_board_snapshot = None
    app.candidate_moves = [(8, 8)]
    app.engine_analysis = object()
    app.recommended_move = (8, 8)
    app.refresh_preview = lambda: None
    app._engine_settings = lambda: EngineSettings()
    app._start_thinking_progress = lambda: None

    started = []

    class FakeThread:
        def __init__(self, target, args, daemon):
            started.append((target, args, daemon))

        def start(self):
            started.append("started")

    with patch.object(app_module.threading, "Thread", FakeThread):
        app._start_recommendation(board, BLACK, "test", [(7, 7, BLACK)])

    assert app.thinking_visual_untrusted is False
    assert app.thinking_untrusted_reason is None
    assert app.pending_finished_recommendation is None
    assert np.array_equal(app.thinking_board_snapshot, board)

    board[7, 7] = EMPTY
    assert app.thinking_board_snapshot[7, 7] == BLACK


def test_app_does_not_expose_auto_color_detection_api():
    assert not hasattr(WuziqiDetectorApp, "auto_detect_color")


def test_color_change_resets_vision_lock():
    class FakeColorVar:
        def get(self):
            return "white"

    class FakeStatus:
        def __init__(self):
            self.messages = []

        def set(self, message):
            self.messages.append(message)

    reset_calls = []

    class FakeVisionEngine:
        def reset_lock(self):
            reset_calls.append(True)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.status_var = FakeStatus()
    app.vision_engine = FakeVisionEngine()
    app.pending_recommendation = None
    app.recommendation_in_progress = False
    app._persistent_engine = None
    app.previous_board = np.ones((15, 15), dtype=np.uint8)
    app.move_history = [(7, 7, BLACK)]
    app.match_time_used_ms = 1
    app.recommended_move = (8, 8)
    app.candidate_moves = [(8, 8)]
    app.engine_analysis = object()
    app.last_state_detection_result = object()
    app.locked_board_detection = object()
    app.auto_played_request_id = 1
    app.auto_play_pending_move = (8, 8)
    app.thinking_board_change_candidate = ("candidate", 1)
    app.thinking_visual_untrusted = True
    app.thinking_untrusted_reason = "mixed_add_remove"
    app.pending_finished_recommendation = {"request_id": 1}
    app.thinking_board_snapshot = np.zeros((15, 15), dtype=np.uint8)

    app.on_color_changed()

    assert reset_calls == [True]
    assert app.previous_board is None
    assert app.locked_board_detection is None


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


def test_detect_board_state_preserves_vision_engine_intersections():
    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[8, 6] = [50.4, 25.6]
    observation = BoardObservation(
        found=True,
        stones=np.zeros((15, 15), dtype=np.uint8),
        confidence=np.ones((15, 15), dtype=np.float32),
        unknown_mask=np.zeros((15, 15), dtype=bool),
        board_quad=None,
        frame_id=1,
        source="legacy_opencv",
        intersections=intersections,
        horizontal_lines=[1.0, 2.0],
        vertical_lines=[3.0, 4.0],
        method="legacy_opencv",
    )

    class FakeVisionEngine:
        def observe(self, image):
            return observation

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.vision_engine = FakeVisionEngine()
    app.locked_board_detection = None

    result = app._detect_board_state(np.zeros((30, 30, 3), dtype=np.uint8))

    assert np.array_equal(result.intersections, intersections)
    assert result.horizontal_lines == [1.0, 2.0]
    assert result.vertical_lines == [3.0, 4.0]
    assert result.method == "legacy_opencv"
    assert screen_point_for_board_move(result, (8, 6), (200, 100, 600, 500)) == (250, 126)


def test_detect_board_state_keeps_missing_intersections_unclickable():
    observation = BoardObservation(
        found=True,
        stones=np.zeros((15, 15), dtype=np.uint8),
        confidence=np.ones((15, 15), dtype=np.float32),
        unknown_mask=np.zeros((15, 15), dtype=bool),
        board_quad=None,
        frame_id=1,
        source="unit",
        intersections=None,
    )

    class FakeVisionEngine:
        def observe(self, image):
            return observation

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.vision_engine = FakeVisionEngine()

    result = app._detect_board_state(np.zeros((30, 30, 3), dtype=np.uint8))

    assert result.intersections is None
    assert screen_point_for_board_move(result, (8, 6), (200, 100, 600, 500)) is None


def test_settings_dialog_exposes_click_mode_switch():
    labels = []
    radio_buttons = []
    combo_boxes = []
    buttons = []

    class FakeWidget:
        def __init__(self, *_args, **_kwargs):
            pass

        def grid(self, *_args, **_kwargs):
            pass

        def bind(self, *_args, **_kwargs):
            pass

        def columnconfigure(self, *_args, **_kwargs):
            pass

    class FakeDialog(FakeWidget):
        def title(self, _value):
            pass

        def transient(self, _parent):
            pass

        def grab_set(self):
            pass

        def resizable(self, *_args):
            pass

        def winfo_reqwidth(self):
            return 240

        def winfo_reqheight(self):
            return 180

        def geometry(self, _value):
            pass

        def destroy(self):
            pass

    class FakeLabel(FakeWidget):
        def __init__(self, *_args, **kwargs):
            labels.append(kwargs.get("text"))
            super().__init__(*_args, **kwargs)

    class FakeRadioButton(FakeWidget):
        def __init__(self, *_args, **kwargs):
            radio_buttons.append(kwargs)
            super().__init__(*_args, **kwargs)

    class FakeCombobox(FakeWidget):
        def __init__(self, *_args, **kwargs):
            combo_boxes.append(kwargs)
            super().__init__(*_args, **kwargs)

    class FakeButton(FakeWidget):
        def __init__(self, *_args, **kwargs):
            buttons.append(kwargs)
            super().__init__(*_args, **kwargs)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = object()
    app.thread_count_var = object()
    app.hash_mb_var = object()
    app.candidate_range_var = object()
    app.click_mode_var = object()
    app.click_mode_display_var = object()
    app.think_mode_var = object()
    app.think_mode_display_var = object()
    app.show_result = object()
    app.auto_play_enabled_var = object()
    app.on_engine_settings_changed = lambda: None
    app.refresh_preview = lambda: None
    app.on_auto_play_changed = lambda: None
    app.update_idletasks = lambda: None
    app.winfo_x = lambda: 10
    app.winfo_y = lambda: 20
    app.winfo_width = lambda: 800
    app.winfo_height = lambda: 600

    with (
        patch.object(app_module.tk, "Toplevel", FakeDialog),
        patch.object(app_module.ttk, "Frame", FakeWidget),
        patch.object(app_module.ttk, "Label", FakeLabel),
        patch.object(app_module.ttk, "Combobox", FakeCombobox),
        patch.object(app_module.ttk, "Spinbox", FakeWidget),
        patch.object(app_module.ttk, "Checkbutton", FakeWidget),
        patch.object(app_module.ttk, "Radiobutton", FakeRadioButton),
        patch.object(app_module.ttk, "Button", FakeButton),
    ):
        app._open_settings_dialog()

    click_mode_buttons = [
        kwargs for kwargs in radio_buttons if kwargs.get("variable") is app.click_mode_var
    ]
    click_mode_boxes = [
        kwargs for kwargs in combo_boxes if kwargs.get("textvariable") is app.click_mode_display_var
    ]
    think_mode_boxes = [
        kwargs for kwargs in combo_boxes if kwargs.get("textvariable") is app.think_mode_display_var
    ]
    assert "落子方式" in labels
    assert "思考模式" in labels
    assert click_mode_buttons == []
    assert len(click_mode_boxes) == 1
    assert click_mode_boxes[0].get("state") == "readonly"
    assert click_mode_boxes[0].get("values") == (
        "单击落子",
        "双击落子",
        "先移到落点，红框后单击",
        "先移到落点，红框后双击",
        "单击落子后点绿色确认",
        "窗口消息单击（测试）",
    )
    assert app_module._click_mode_key("单击落子后点绿色确认") == "single_confirm"
    assert app_module._click_mode_key("窗口消息单击（测试）") == "window_message"
    assert len(think_mode_boxes) == 1
    assert think_mode_boxes[0].get("state") == "readonly"
    assert think_mode_boxes[0].get("values") == (
        "Rapfi 模仿",
        "Rapfi 限时深算",
        "快速战斗",
        "稳健战斗",
        "深度分析",
    )
    assert any(button.get("text") == "键鼠输入自检" and button.get("command") == app._run_input_probe_clicked for button in buttons)


def test_run_input_probe_clicked_reports_success_to_status():
    class FakeStatus:
        def __init__(self):
            self.value = ""

        def set(self, value):
            self.value = value

    class ProbeResult:
        supported = True
        moved = True
        reason = "moved"
        start = (100, 200)
        target = (140, 200)
        after_set_cursor = (140, 200)
        after_absolute_move = None
        restored = (100, 200)
        set_cursor_last_error = None
        absolute_move_sent = None

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.status_var = FakeStatus()

    with patch.object(app_module, "probe_cursor_move", lambda: ProbeResult()):
        app._run_input_probe_clicked()

    assert "键鼠输入自检：成功" in app.status_var.value
    assert "起点=(100, 200)" in app.status_var.value
    assert "目标=(140, 200)" in app.status_var.value


def test_run_input_probe_clicked_reports_failure_to_status():
    class FakeStatus:
        def __init__(self):
            self.value = ""

        def set(self, value):
            self.value = value

    class ProbeResult:
        supported = True
        moved = False
        reason = "cursor_did_not_reach_target"
        start = (100, 200)
        target = (140, 200)
        after_set_cursor = (100, 200)
        after_absolute_move = (100, 200)
        restored = (100, 200)
        set_cursor_last_error = 5
        absolute_move_sent = False

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.status_var = FakeStatus()

    with patch.object(app_module, "probe_cursor_move", lambda: ProbeResult()):
        app._run_input_probe_clicked()

    assert "键鼠输入自检：失败" in app.status_var.value
    assert "last_error=5" in app.status_var.value


def test_click_screen_point_uses_selected_click_mode():
    class FakeVar:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

    calls = []
    message_calls = []
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)

    def fake_click(point, double_click=False, hover_then_click=False):
        calls.append((point, double_click, hover_then_click))
        return True

    with patch.object(app_module, "click_screen_point", fake_click):
        with patch.object(app_module, "click_screen_point_via_window_message", lambda point: message_calls.append(point) or True):
            app.click_mode_var = FakeVar("single")
            app._click_screen_point((100, 200))
            app.click_mode_var = FakeVar("double")
            app._click_screen_point((120, 240))
            app.click_mode_var = FakeVar("hover_then_click")
            app._click_screen_point((140, 260))
            app.click_mode_var = FakeVar("hover_then_double_click")
            app._click_screen_point((160, 280))
            app.click_mode_var = FakeVar("window_message")
            app._click_screen_point((180, 300))

    assert calls == [
        ((100, 200), False, False),
        ((120, 240), True, False),
        ((140, 260), False, True),
        ((160, 280), True, True),
    ]
    assert message_calls == [(180, 300)]


def test_click_screen_point_logs_selected_click_mode(caplog):
    caplog.set_level(app_module.logging.INFO, logger=app_module.__name__)

    class FakeVar:
        def get(self):
            return "hover_then_click"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.click_mode_var = FakeVar()

    with patch.object(app_module, "click_screen_point", lambda *_args, **_kwargs: True):
        app._click_screen_point((140, 260))

    assert "auto click mode=hover_then_click point=(140, 260)" in caplog.text


def test_win32_input_adapter_exports_click_function():
    from wuziqi_detector.adapters import win32_input

    assert hasattr(win32_input, "click_screen_point")
    assert hasattr(win32_input, "click_screen_point_via_window_message")
    assert hasattr(win32_input, "enable_windows_dpi_awareness")


def test_click_screen_point_via_window_message_posts_client_click_messages():
    events = []

    class FakeUser32:
        def WindowFromPoint(self, point):
            events.append(("window_from_point", point.x, point.y))
            return 321

        def ScreenToClient(self, hwnd, point_ref):
            events.append(("screen_to_client", hwnd, point_ref._obj.x, point_ref._obj.y))
            point_ref._obj.x = 10
            point_ref._obj.y = 20
            return True

        def PostMessageW(self, hwnd, message, wparam, lparam):
            events.append(("post", hwnd, message, wparam, lparam))
            return True

        def GetWindowTextLengthW(self, _hwnd):
            return 0

        def GetClassNameW(self, _hwnd, _buffer, _max_count):
            return 0

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert app_module.click_screen_point_via_window_message((100, 200))

    assert events == [
        ("window_from_point", 100, 200),
        ("screen_to_client", 321, 100, 200),
        ("post", 321, app_module.WM_MOUSEMOVE, 0, (20 << 16) | 10),
        ("post", 321, app_module.WM_LBUTTONDOWN, app_module.MK_LBUTTON, (20 << 16) | 10),
        ("sleep", 0.06),
        ("post", 321, app_module.WM_LBUTTONUP, 0, (20 << 16) | 10),
    ]


def test_click_screen_point_via_window_message_logs_last_error_when_post_fails(caplog):
    caplog.set_level(app_module.logging.INFO, logger=win32_input.__name__)

    class FakeUser32:
        def WindowFromPoint(self, _point):
            return 321

        def ScreenToClient(self, _hwnd, point_ref):
            point_ref._obj.x = 10
            point_ref._obj.y = 20
            return True

        def PostMessageW(self, _hwnd, _message, _wparam, _lparam):
            return False

        def GetWindowTextLengthW(self, _hwnd):
            return 0

        def GetClassNameW(self, _hwnd, _buffer, _max_count):
            return 0

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.ctypes, "get_last_error", lambda: 5, create=True),
    ):
        assert not app_module.click_screen_point_via_window_message((100, 200))

    assert "window-message click PostMessageW failed" in caplog.text
    assert "last_error=5" in caplog.text


def test_click_screen_point_hover_then_click_activates_target_and_uses_send_input():
    events = []

    class FakeUser32:
        def WindowFromPoint(self, point):
            events.append(("window_from_point", point.x, point.y))
            return 321

        def SetForegroundWindow(self, hwnd):
            events.append(("foreground", hwnd))
            return True

        def SetCursorPos(self, x, y):
            events.append(("move", x, y))

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = 100
            point_ref._obj.y = 200
            events.append(("get_cursor", 100, 200))
            return True

        def SendInput(self, count, _inputs, _size):
            events.append(("send_input", count))
            return count

        def mouse_event(self, flag, _dx, _dy, _data, _extra):
            events.append(("mouse", flag))

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert app_module.click_screen_point((100, 200), hover_then_click=True)

    assert events == [
        ("move", 100, 200),
        ("get_cursor", 100, 200),
        ("sleep", 0.45),
        ("window_from_point", 100, 200),
        ("foreground", 321),
        ("send_input", 1),
        ("sleep", 0.06),
        ("send_input", 1),
    ]


def test_click_screen_point_hover_then_click_activates_root_window_when_available():
    events = []

    class FakeUser32:
        def WindowFromPoint(self, point):
            events.append(("window_from_point", point.x, point.y))
            return 321

        def GetAncestor(self, hwnd, flag):
            events.append(("ancestor", hwnd, flag))
            return 999

        def SetForegroundWindow(self, hwnd):
            events.append(("foreground", hwnd))
            return True

        def SetCursorPos(self, x, y):
            events.append(("move", x, y))

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = 100
            point_ref._obj.y = 200
            events.append(("get_cursor", 100, 200))
            return True

        def SendInput(self, count, _inputs, _size):
            events.append(("send_input", count))
            return count

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert app_module.click_screen_point((100, 200), hover_then_click=True)

    assert events[:6] == [
        ("move", 100, 200),
        ("get_cursor", 100, 200),
        ("sleep", 0.45),
        ("window_from_point", 100, 200),
        ("ancestor", 321, 2),
        ("foreground", 999),
    ]


def test_click_screen_point_hover_then_click_retries_with_absolute_move_when_cursor_misses():
    events = []

    class FakeUser32:
        def __init__(self):
            self.cursor_reads = [(70, 180), (100, 200)]

        def WindowFromPoint(self, point):
            events.append(("window_from_point", point.x, point.y))
            return 321

        def SetForegroundWindow(self, hwnd):
            events.append(("foreground", hwnd))
            return True

        def SetCursorPos(self, x, y):
            events.append(("move", x, y))

        def GetCursorPos(self, point_ref):
            x, y = self.cursor_reads.pop(0)
            point_ref._obj.x = x
            point_ref._obj.y = y
            events.append(("get_cursor", x, y))
            return True

        def GetSystemMetrics(self, metric):
            metrics = {
                76: 0,
                77: 0,
                78: 2560,
                79: 1600,
            }
            return metrics[metric]

        def SendInput(self, count, inputs, _size):
            flags = inputs._obj.mi.dwFlags
            dx = inputs._obj.mi.dx
            dy = inputs._obj.mi.dy
            events.append(("send_input", count, flags, dx, dy))
            return count

        def mouse_event(self, flag, _dx, _dy, _data, _extra):
            events.append(("mouse", flag))

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert app_module.click_screen_point((100, 200), hover_then_click=True)

    assert events == [
        ("move", 100, 200),
        ("get_cursor", 70, 180),
        ("send_input", 1, 49153, 2561, 8197),
        ("get_cursor", 100, 200),
        ("sleep", 0.45),
        ("window_from_point", 100, 200),
        ("foreground", 321),
        ("send_input", 1, app_module.MOUSEEVENTF_LEFTDOWN, 0, 0),
        ("sleep", 0.06),
        ("send_input", 1, app_module.MOUSEEVENTF_LEFTUP, 0, 0),
    ]


def test_click_screen_point_clicks_when_cursor_lands_near_target():
    events = []

    class FakeUser32:
        def SetCursorPos(self, x, y):
            events.append(("move", x, y))
            return False

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = 110
            point_ref._obj.y = 211
            events.append(("get_cursor", 110, 211))
            return True

        def SendInput(self, count, inputs, _size):
            events.append(("send_input", count, inputs._obj.mi.dwFlags))
            return count

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert app_module.click_screen_point((100, 200))

    assert events == [
        ("move", 100, 200),
        ("get_cursor", 110, 211),
        ("send_input", 1, app_module.MOUSEEVENTF_LEFTDOWN),
        ("sleep", 0.06),
        ("send_input", 1, app_module.MOUSEEVENTF_LEFTUP),
    ]


def test_click_screen_point_uses_mouse_event_move_when_cursor_still_misses_after_absolute_move():
    events = []

    class FakeUser32:
        def __init__(self):
            self.cursor_reads = [(70, 180), (70, 180), (100, 200)]

        def WindowFromPoint(self, point):
            events.append(("window_from_point", point.x, point.y))
            return 321

        def SetForegroundWindow(self, hwnd):
            events.append(("foreground", hwnd))
            return True

        def SetCursorPos(self, x, y):
            events.append(("move", x, y))

        def GetCursorPos(self, point_ref):
            x, y = self.cursor_reads.pop(0)
            point_ref._obj.x = x
            point_ref._obj.y = y
            events.append(("get_cursor", x, y))
            return True

        def GetSystemMetrics(self, metric):
            metrics = {
                76: 0,
                77: 0,
                78: 2560,
                79: 1600,
            }
            return metrics[metric]

        def SendInput(self, count, inputs, _size):
            flags = inputs._obj.mi.dwFlags
            events.append(("send_input", count, flags, inputs._obj.mi.dx, inputs._obj.mi.dy))
            return count

        def mouse_event(self, flag, dx, dy, _data, _extra):
            events.append(("mouse", flag, dx, dy))

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert app_module.click_screen_point((100, 200), hover_then_click=True)

    assert events == [
        ("move", 100, 200),
        ("get_cursor", 70, 180),
        ("send_input", 1, 49153, 2561, 8197),
        ("get_cursor", 70, 180),
        ("mouse", 49153, 2561, 8197),
        ("get_cursor", 100, 200),
        ("sleep", 0.45),
        ("window_from_point", 100, 200),
        ("foreground", 321),
        ("send_input", 1, app_module.MOUSEEVENTF_LEFTDOWN, 0, 0),
        ("sleep", 0.06),
        ("send_input", 1, app_module.MOUSEEVENTF_LEFTUP, 0, 0),
    ]


def test_click_screen_point_returns_false_when_all_move_attempts_miss():
    events = []

    class FakeUser32:
        def WindowFromPoint(self, point):
            events.append(("window_from_point", point.x, point.y))
            return 321

        def SetForegroundWindow(self, hwnd):
            events.append(("foreground", hwnd))
            return True

        def SetCursorPos(self, x, y):
            events.append(("move", x, y))

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = 70
            point_ref._obj.y = 180
            events.append(("get_cursor", 70, 180))
            return True

        def GetSystemMetrics(self, metric):
            metrics = {
                76: 0,
                77: 0,
                78: 2560,
                79: 1600,
            }
            return metrics[metric]

        def SendInput(self, count, inputs, _size):
            events.append(("send_input", count, inputs._obj.mi.dwFlags, inputs._obj.mi.dx, inputs._obj.mi.dy))
            return count

        def mouse_event(self, flag, dx, dy, _data, _extra):
            events.append(("mouse", flag, dx, dy))

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert not app_module.click_screen_point((100, 200), hover_then_click=True)

    assert ("send_input", 1, app_module.MOUSEEVENTF_LEFTDOWN, 0, 0) not in events


def test_click_screen_point_logs_last_error_when_cursor_move_fails(caplog):
    caplog.set_level(app_module.logging.INFO, logger=win32_input.__name__)

    class FakeUser32:
        def SetCursorPos(self, _x, _y):
            return False

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = 70
            point_ref._obj.y = 180
            return True

        def GetSystemMetrics(self, metric):
            metrics = {
                76: 0,
                77: 0,
                78: 2560,
                79: 1600,
            }
            return metrics[metric]

        def SendInput(self, _count, _inputs, _size):
            return 0

        def mouse_event(self, _flag, _dx, _dy, _data, _extra):
            return None

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.ctypes, "get_last_error", lambda: 5, create=True),
    ):
        assert not app_module.click_screen_point((100, 200))

    assert "SetCursorPos failed target=(100, 200) last_error=5" in caplog.text


def test_click_screen_point_logs_last_error_when_absolute_move_send_input_fails(caplog):
    caplog.set_level(app_module.logging.INFO, logger=win32_input.__name__)

    class FakeUser32:
        def SetCursorPos(self, _x, _y):
            return True

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = 70
            point_ref._obj.y = 180
            return True

        def GetSystemMetrics(self, metric):
            metrics = {
                76: 0,
                77: 0,
                78: 2560,
                79: 1600,
            }
            return metrics[metric]

        def SendInput(self, _count, _inputs, _size):
            return 0

        def mouse_event(self, _flag, _dx, _dy, _data, _extra):
            return None

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.ctypes, "get_last_error", lambda: 5, create=True),
    ):
        assert not app_module.click_screen_point((100, 200))

    assert "absolute SendInput move returned 0 dx=2561 dy=8197 last_error=5" in caplog.text


def test_click_screen_point_logs_last_error_when_button_send_input_fails(caplog):
    caplog.set_level(app_module.logging.INFO, logger=win32_input.__name__)
    events = []

    class FakeUser32:
        def SetCursorPos(self, x, y):
            events.append(("move", x, y))
            return True

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = 100
            point_ref._obj.y = 200
            return True

        def SendInput(self, count, inputs, _size):
            events.append(("send_input", count, inputs._obj.mi.dwFlags))
            return 0

        def mouse_event(self, flag, _dx, _dy, _data, _extra):
            events.append(("mouse", flag))

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.ctypes, "get_last_error", lambda: 5, create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert app_module.click_screen_point((100, 200))

    assert "SendInput returned 0 flag=2 last_error=5" in caplog.text
    assert "SendInput returned 0 flag=4 last_error=5" in caplog.text


def test_click_screen_point_falls_back_to_mouse_event_when_send_input_is_unavailable():
    events = []

    class FakeUser32:
        def SetCursorPos(self, x, y):
            events.append(("move", x, y))

        def GetCursorPos(self, _point_ref):
            events.append(("get_cursor_failed",))
            return False

        def mouse_event(self, flag, _dx, _dy, _data, _extra):
            events.append(("mouse", flag))

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda seconds: events.append(("sleep", seconds))),
    ):
        assert app_module.click_screen_point((100, 200))

    assert events == [
        ("move", 100, 200),
        ("get_cursor_failed",),
        ("mouse", app_module.MOUSEEVENTF_LEFTDOWN),
        ("sleep", 0.06),
        ("mouse", app_module.MOUSEEVENTF_LEFTUP),
    ]


def test_auto_play_logs_pending_move_diagnostics(caplog):
    class FakeVar:
        def get(self):
            return True

    class FakeColorVar:
        def get(self):
            return "white"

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
    app.own_color_var = FakeColorVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 8] = BLACK
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=stones,
    )
    app.status_var = FakeStatus()
    app._schedule_fast_redetect = lambda: None
    app._click_screen_point = lambda point: None

    with caplog.at_level("INFO", logger="app"):
        app._maybe_auto_play_recommendation({"request_id": 12, "move": (7, 7)})

    assert "auto_play_sync clicked" in caplog.text
    assert "request_id=12" in caplog.text
    assert "pending_move=(7, 7)" in caplog.text


def test_auto_play_clicks_once_for_finished_recommendation():
    class FakeVar:
        def get(self):
            return True

    class FakeColorVar:
        def get(self):
            return "white"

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
    app.own_color_var = FakeColorVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 8] = BLACK
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=stones,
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


def test_auto_play_sets_confirm_pending_after_clicking_move():
    class FakeVar:
        def get(self):
            return True

    class FakeClickModeVar:
        def get(self):
            return "single_confirm"

    class FakeColorVar:
        def get(self):
            return "white"

    class FakeStatus:
        def get(self):
            return ""

        def set(self, value):
            self.value = value

    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[7, 7] = [20, 30]
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 8] = BLACK

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_enabled_var = FakeVar()
    app.own_color_var = FakeColorVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.auto_play_confirm_pending = False
    app.auto_play_confirm_clicked = False
    app.click_mode_var = FakeClickModeVar()
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=stones,
    )
    app.status_var = FakeStatus()
    app._click_screen_point = lambda point: None
    app._schedule_fast_redetect = lambda: None

    app._maybe_auto_play_recommendation({"request_id": 12, "move": (7, 7)})

    assert app.auto_play_confirm_pending is True
    assert app.auto_play_confirm_clicked is False


def test_auto_play_does_not_set_confirm_pending_for_plain_single_click():
    class FakeVar:
        def get(self):
            return True

    class FakeClickModeVar:
        def get(self):
            return "single"

    class FakeColorVar:
        def get(self):
            return "white"

    class FakeStatus:
        def get(self):
            return ""

        def set(self, value):
            self.value = value

    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[7, 7] = [20, 30]
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 8] = BLACK

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_enabled_var = FakeVar()
    app.own_color_var = FakeColorVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.auto_play_confirm_pending = False
    app.auto_play_confirm_clicked = False
    app.click_mode_var = FakeClickModeVar()
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=stones,
    )
    app.status_var = FakeStatus()
    app._click_screen_point = lambda point: None
    app._schedule_fast_redetect = lambda: None

    app._maybe_auto_play_recommendation({"request_id": 12, "move": (7, 7)})

    assert app.auto_play_confirm_pending is False
    assert app.auto_play_confirm_clicked is False


def test_auto_play_uses_state_detection_snapshot_instead_of_observed_noise():
    class FakeVar:
        def get(self):
            return True

    class FakeColorVar:
        def get(self):
            return "white"

    class FakeStatus:
        def __init__(self):
            self.messages = []

        def get(self):
            return self.messages[-1] if self.messages else ""

        def set(self, value):
            self.messages.append(value)

    stable_intersections = np.zeros((15, 15, 2), dtype=np.float32)
    stable_intersections[7, 7] = [20, 30]
    noisy_intersections = np.zeros((15, 15, 2), dtype=np.float32)
    noisy_intersections[7, 7] = [90, 110]
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 8] = BLACK
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_enabled_var = FakeVar()
    app.own_color_var = FakeColorVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.last_state_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=stable_intersections,
        stones=stones,
    )
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=noisy_intersections,
        stones=stones.copy(),
    )
    app.status_var = FakeStatus()
    app._schedule_fast_redetect = lambda: None
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    app._maybe_auto_play_recommendation({"request_id": 12, "move": (7, 7)})

    assert clicks == [(120, 230)]


def test_auto_play_skips_when_it_is_not_own_turn():
    class FakeVar:
        def get(self):
            return True

    class FakeColorVar:
        def get(self):
            return "white"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_enabled_var = FakeVar()
    app.own_color_var = FakeColorVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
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

    app._maybe_auto_play_recommendation({"request_id": 12, "move": (7, 7)})

    assert clicks == []
    assert app.auto_play_pending_move is None


def test_no_move_recommendation_does_not_restart_on_same_own_turn_board():
    class FakeEnabledVar:
        def get(self):
            return False

    class FakeColorVar:
        def get(self):
            return "white"

    class FakeStatus:
        def __init__(self):
            self.messages = []

        def set(self, value):
            self.messages.append(value)

    class FakeKernel:
        def __init__(self):
            self.commands = []

        def handle(self, command):
            self.commands.append(command)

    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_enabled_var = FakeEnabledVar()
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=1)
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.auto_play_confirm_pending = False
    app.auto_play_confirm_clicked = False
    app.recommendation_in_progress = False
    app.recommended_move = None
    app.candidate_moves = []
    app.engine_analysis = None
    app.image_bgr = None
    app.last_detection_result = None
    app.last_state_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=board.copy(),
    )
    app.status_var = FakeStatus()
    app.refresh_preview = lambda: None
    app._ensure_application_kernel = lambda: FakeKernel()
    started = []
    app._start_recommendation = lambda next_board, own_color, note, move_history: started.append(
        (next_board.copy(), own_color, note, list(move_history))
    )

    app._accept_finished_recommendation(
        {
            "request_id": 12,
            "move": None,
            "source": "计算失败",
            "status": "error",
            "urgent_moves": [],
            "engine_move": None,
            "candidates": [],
            "analysis": None,
            "elapsed_ms": 5200,
            "error": "rapfi 没有返回落点",
        }
    )
    app._update_recommendation(
        BoardDetectionResult(
            found=True,
            horizontal_lines=[],
            vertical_lines=[],
            intersections=np.zeros((15, 15, 2), dtype=np.float32),
            stones=board.copy(),
        )
    )

    assert started == []
    assert app.recommendation_note == "当前局面没有可用推荐，等待棋盘变化或手动重新思考"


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


def test_auto_play_clicks_confirm_button_when_pending_confirmation(monkeypatch):
    class FakeVar:
        def get(self):
            return "single_confirm"

    class FakeDetection:
        center = (40, 30)
        area = 500
        bbox = (20, 15, 40, 30)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_pending_move = (7, 7)
    app.auto_play_confirm_pending = True
    app.auto_play_confirm_clicked = False
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.image_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    app.click_mode_var = FakeVar()
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    monkeypatch.setattr(app_module, "detect_confirm_button", lambda image: FakeDetection(), raising=False)

    assert WuziqiDetectorApp._try_auto_play_confirm_button(app) is True
    assert clicks == [(140, 230)]
    assert app.auto_play_confirm_clicked is True


def test_auto_play_confirm_button_is_disabled_for_plain_single_click(monkeypatch):
    class FakeVar:
        def get(self):
            return "single"

    class FakeDetection:
        center = (40, 30)
        area = 500
        bbox = (20, 15, 40, 30)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_pending_move = (7, 7)
    app.auto_play_confirm_pending = True
    app.auto_play_confirm_clicked = False
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.image_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    app.click_mode_var = FakeVar()
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    monkeypatch.setattr(app_module, "detect_confirm_button", lambda image: FakeDetection())

    assert app._try_auto_play_confirm_button() is False
    assert clicks == []
    assert app.auto_play_confirm_clicked is False


def test_auto_play_confirm_button_is_enabled_for_confirm_click_mode(monkeypatch):
    class FakeVar:
        def get(self):
            return "single_confirm"

    class FakeDetection:
        center = (40, 30)
        area = 500
        bbox = (20, 15, 40, 30)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_pending_move = (7, 7)
    app.auto_play_confirm_pending = True
    app.auto_play_confirm_clicked = False
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.image_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    app.click_mode_var = FakeVar()
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    monkeypatch.setattr(app_module, "detect_confirm_button", lambda image: FakeDetection())

    assert app._try_auto_play_confirm_button() is True
    assert clicks == [(140, 230)]
    assert app.auto_play_confirm_clicked is True


def test_auto_play_confirm_button_does_not_click_when_absent(monkeypatch):
    class FakeVar:
        def get(self):
            return "single_confirm"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_pending_move = (7, 7)
    app.auto_play_confirm_pending = True
    app.auto_play_confirm_clicked = False
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.image_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    app.click_mode_var = FakeVar()
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    monkeypatch.setattr(app_module, "detect_confirm_button", lambda image: None)

    assert app._try_auto_play_confirm_button() is False
    assert clicks == []
    assert app.auto_play_confirm_clicked is False


def test_auto_play_confirm_button_clicks_only_once(monkeypatch):
    class FakeVar:
        def get(self):
            return "single_confirm"

    class FakeDetection:
        center = (40, 30)
        area = 500
        bbox = (20, 15, 40, 30)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.auto_play_pending_move = (7, 7)
    app.auto_play_confirm_pending = True
    app.auto_play_confirm_clicked = False
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.image_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    app.click_mode_var = FakeVar()
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    monkeypatch.setattr(app_module, "detect_confirm_button", lambda image: FakeDetection())

    assert app._try_auto_play_confirm_button() is True
    assert app._try_auto_play_confirm_button() is False
    assert clicks == [(140, 230)]


def test_fast_redetect_tries_confirm_button_before_detecting_board():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.tracked_region_rect = (10, 20, 30, 40)
    app.continuous_after_id = object()
    app.auto_play_pending_move = (7, 7)
    calls = []
    app.after = lambda _delay, callback: callback()
    app.capture_tracked_region = lambda: calls.append("capture") or True
    app._try_auto_play_confirm_button = lambda: calls.append("confirm") or True
    app._detect_loaded_image = lambda show_busy: calls.append(("detect", show_busy))

    app._schedule_fast_redetect(delays_ms=(1, 2))

    assert calls == ["capture", "confirm", ("detect", False)]


def test_update_recommendation_releases_pending_move_when_opponent_occupies_it():
    class FakeColorVar:
        def get(self):
            return "white"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = (7, 7)
    app.previous_board = np.zeros((15, 15), dtype=np.uint8)
    app.recommended_move = (7, 7)
    app.move_history = []
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    started = []
    app._start_recommendation = lambda board, own_color, note, move_history: started.append((board.copy(), own_color, note, list(move_history)))

    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = BLACK
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=stones,
    )

    app._update_recommendation(result)

    assert app.auto_play_pending_move == (7, 7)
    assert started == []

    app._update_recommendation(result)

    assert app.auto_play_pending_move is None
    assert started
    assert started[-1][1] == WHITE


def test_update_recommendation_waits_for_stable_move_before_sync():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = None
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    started = []
    app._start_recommendation = lambda next_board, own_color, note, move_history: started.append(
        (next_board.copy(), own_color, note, list(move_history))
    )

    observed = board.copy()
    observed[6, 8] = WHITE
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=observed,
    )

    app._update_recommendation(result)

    assert started == []
    assert np.array_equal(app.previous_board, board)
    assert app.move_history == [(7, 7, BLACK)]
    assert app.board_tracker.pending_move_frames == 1

    app._update_recommendation(result)

    assert len(started) == 1
    assert np.array_equal(app.previous_board, observed)
    assert app.move_history == [(7, 7, BLACK), (6, 8, WHITE)]
    assert started[0][1] == BLACK


def test_update_recommendation_fast_syncs_single_manual_move():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = None
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    started = []
    app._start_recommendation = lambda next_board, own_color, note, move_history: started.append(
        (next_board.copy(), own_color, note, list(move_history))
    )

    observed = board.copy()
    observed[6, 8] = WHITE
    confidence = np.ones((15, 15), dtype=np.float32)
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=observed,
        confidence=confidence,
    )

    app._update_recommendation(result)

    assert len(started) == 1
    assert np.array_equal(app.previous_board, observed)
    assert app.move_history == [(7, 7, BLACK), (6, 8, WHITE)]
    assert started[0][1] == BLACK


def test_update_recommendation_resets_vision_lock_on_relock_requested():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (6, 8, BLACK),
        (8, 8, WHITE),
        (6, 7, BLACK),
    ]:
        board[row, col] = stone
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK), (8, 8, WHITE), (6, 7, BLACK)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, relock_after_obstructed=1, stable_move_frames=2)
    app.recommended_move = None
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.locked_board_detection = object()
    started = []

    def fake_start_recommendation(next_board, own_color, note, move_history):
        app.recommendation_in_progress = True
        started.append((next_board.copy(), own_color, note, list(move_history)))

    app._start_recommendation = fake_start_recommendation

    reset_calls = []

    class FakeVisionEngine:
        def reset_lock(self):
            reset_calls.append(True)

    app.vision_engine = FakeVisionEngine()

    obstructed = np.full((15, 15), BLACK, dtype=np.uint8)
    obstructed_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=obstructed,
    )

    app._update_recommendation(obstructed_result)

    assert len(reset_calls) == 1


def test_update_recommendation_recovers_opponent_move_after_removed_stone_occlusion():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[7, 8] = WHITE
    board[6, 8] = BLACK
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = None
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.thinking_board_change_candidate = None
    app.pending_finished_recommendation = None
    app.thinking_board_snapshot = None
    app.thinking_visual_untrusted = False
    app.thinking_untrusted_reason = None
    app.locked_board_detection = object()
    started = []

    def fake_start_recommendation(next_board, own_color, note, move_history):
        app.recommendation_in_progress = True
        started.append((next_board.copy(), own_color, note, list(move_history)))

    app._start_recommendation = fake_start_recommendation

    obstructed = board.copy()
    obstructed[6, 8] = EMPTY
    low_confidence = np.ones((15, 15), dtype=np.float32)
    low_confidence[6, 8] = 0.30
    obstructed_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=obstructed,
        confidence=low_confidence,
    )

    app._update_recommendation(obstructed_result)

    assert started == []
    assert np.array_equal(app.previous_board, board)
    assert app.move_history == [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK)]

    recovered = board.copy()
    recovered[8, 8] = WHITE
    recovered_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=recovered,
        confidence=np.ones((15, 15), dtype=np.float32),
    )

    app._update_recommendation(recovered_result)

    assert len(started) == 1
    assert np.array_equal(app.previous_board, recovered)
    assert app.move_history == [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK), (8, 8, WHITE)]
    assert np.array_equal(started[0][0], recovered)
    assert started[0][1] == BLACK


def test_update_recommendation_retries_pending_auto_move_when_view_recovers_without_it():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[7, 8] = WHITE
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = (6, 8)
    app.auto_play_pending_move = (6, 8)
    app.auto_played_request_id = 4
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[6, 8] = [40, 50]
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=board.copy(),
    )
    scheduled = []
    clicks = []
    started = []
    app._schedule_fast_redetect = lambda: scheduled.append(True)
    app._click_screen_point = lambda point: clicks.append(point)
    app._start_recommendation = lambda next_board, own_color, note, move_history: started.append(
        (next_board.copy(), own_color, note, list(move_history))
    )
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=board.copy(),
    )

    app._update_recommendation(result)

    assert clicks == [(140, 250)]
    assert scheduled == [True]
    assert started == []
    assert app.auto_play_pending_move == (6, 8)
    assert np.array_equal(app.previous_board, board)
    assert app.move_history == [(7, 7, BLACK), (7, 8, WHITE)]


def test_update_recommendation_retries_pending_auto_move_while_thinking_when_view_recovers_without_it():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[7, 8] = WHITE
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = (6, 8)
    app.auto_play_pending_move = (6, 8)
    app.auto_played_request_id = 4
    app.recommendation_in_progress = True
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.thinking_board_change_candidate = None
    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[6, 8] = [40, 50]
    scheduled = []
    clicks = []
    app._schedule_fast_redetect = lambda: scheduled.append(True)
    app._click_screen_point = lambda point: clicks.append(point)
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=board.copy(),
    )

    app._update_recommendation(result)

    assert clicks == [(140, 250)]
    assert scheduled == [True]
    assert app.thinking_board_change_candidate is None
    assert app.auto_play_pending_move == (6, 8)
    assert np.array_equal(app.previous_board, board)
    assert app.move_history == [(7, 7, BLACK), (7, 8, WHITE)]


def test_update_recommendation_syncs_pending_auto_move_while_thinking_when_it_appears():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[7, 8] = WHITE
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = (6, 8)
    app.auto_play_pending_move = (6, 8)
    app.auto_played_request_id = 4
    app.recommendation_in_progress = True
    app.recommendation_request_id = 12
    app.pending_recommendation = None
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.thinking_board_change_candidate = None
    app._persistent_engine = None
    app._stop_thinking_progress = lambda *_args, **_kwargs: None
    obstructed = board.copy()
    obstructed[0, 0] = BLACK
    obstructed[1, 1] = WHITE
    app.board_tracker.observe(obstructed, own_color=BLACK, pending_move=(6, 8))

    applied = []
    app._apply_board_change = lambda next_board, change, own_color, sync_state=True: applied.append(
        (next_board.copy(), change, own_color, sync_state)
    )

    observed = board.copy()
    observed[6, 8] = BLACK
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=observed,
    )

    app._update_recommendation(result)
    app._update_recommendation(result)

    assert app.auto_play_pending_move is None
    assert app.recommendation_in_progress is False
    assert app.thinking_board_change_candidate is None
    assert np.array_equal(app.previous_board, observed)
    assert app.move_history == [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK)]
    assert len(applied) == 1
    assert applied[0][1].kind == "own_move_confirmed"
    assert applied[0][1].move == (6, 8)
    assert applied[0][2] == BLACK
    assert applied[0][3] is False


def test_update_recommendation_ignores_transient_board_change_while_thinking():
    class FakeColorVar:
        def get(self):
            return "white"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    original_board = np.zeros((15, 15), dtype=np.uint8)
    original_board[7, 7] = BLACK
    app.previous_board = original_board.copy()
    app.move_history = [(7, 7, BLACK)]
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.candidate_moves = []
    app.engine_analysis = None
    started = []
    app._start_recommendation = lambda board, own_color, note, move_history: started.append(
        (board.copy(), own_color, note, list(move_history))
    )

    noisy_stones = app.previous_board.copy()
    noisy_stones[6, 8] = BLACK
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=noisy_stones,
    )

    app._update_recommendation(result)

    assert started == []
    assert np.array_equal(app.previous_board, original_board)
    assert app.move_history == [(7, 7, BLACK)]


def test_update_recommendation_fast_syncs_opponent_move_while_thinking():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[7, 8] = WHITE
    board[6, 8] = BLACK
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.recommendation_request_id = 12
    app.pending_recommendation = None
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.thinking_board_change_candidate = None
    app._persistent_engine = None
    app._stop_thinking_progress = lambda *_args, **_kwargs: None
    started = []

    def fake_start_recommendation(next_board, own_color, note, move_history):
        app.recommendation_request_id += 1
        app.recommendation_in_progress = True
        started.append((next_board.copy(), own_color, note, list(move_history)))

    app._start_recommendation = fake_start_recommendation

    observed = board.copy()
    observed[8, 8] = WHITE
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=observed,
        confidence=np.ones((15, 15), dtype=np.float32),
    )

    app._update_recommendation(result)

    assert app.recommendation_in_progress is True
    assert app.recommendation_request_id == 14
    assert app.thinking_board_change_candidate is None
    assert np.array_equal(app.previous_board, observed)
    assert app.move_history == [(7, 7, BLACK), (7, 8, WHITE), (6, 8, BLACK), (8, 8, WHITE)]
    assert len(started) == 1
    assert np.array_equal(started[0][0], observed)
    assert started[0][1] == BLACK


def test_update_recommendation_keeps_search_when_detection_matches_thinking_snapshot():
    class FakeColorVar:
        def get(self):
            return "white"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    empty_board = np.zeros((15, 15), dtype=np.uint8)
    thinking_board = empty_board.copy()
    thinking_board[7, 7] = BLACK
    app.previous_board = empty_board.copy()
    app.move_history = []
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.recommendation_request_id = 12
    app.pending_recommendation = None
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.thinking_board_change_candidate = ("stale", 1)
    app.thinking_visual_untrusted = True
    app.thinking_untrusted_reason = "low_confidence_added_stone"
    app.thinking_board_snapshot = thinking_board.copy()

    cancelled = []
    started = []
    app._cancel_recommendation = lambda: cancelled.append(True)
    app._start_recommendation = lambda board, own_color, note, move_history: started.append(
        (board.copy(), own_color, note, list(move_history))
    )

    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=thinking_board.copy(),
        confidence=np.ones((15, 15), dtype=np.float32),
    )

    app._update_recommendation(result)
    app._update_recommendation(result)

    assert cancelled == []
    assert started == []
    assert app.recommendation_in_progress is True
    assert app.recommendation_request_id == 12
    assert app.thinking_board_change_candidate is None
    assert app.thinking_visual_untrusted is False
    assert app.thinking_untrusted_reason is None
    assert np.array_equal(app.previous_board, empty_board)
    assert app.move_history == []


def test_update_recommendation_holds_repeated_board_change_while_thinking():
    class FakeColorVar:
        def get(self):
            return "white"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    original_board = np.zeros((15, 15), dtype=np.uint8)
    original_board[7, 7] = BLACK
    original_board[6, 8] = WHITE
    app.previous_board = original_board.copy()
    app.move_history = [(7, 7, BLACK), (6, 8, WHITE)]
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.candidate_moves = []
    app.engine_analysis = None
    started = []
    app._start_recommendation = lambda board, own_color, note, move_history: started.append(
        (board.copy(), own_color, note, list(move_history))
    )

    changed_stones = original_board.copy()
    changed_stones[6, 8] = EMPTY
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=changed_stones,
    )

    app._update_recommendation(result)
    app._update_recommendation(result)

    assert started == []
    assert np.array_equal(app.previous_board, original_board)
    assert app.move_history == [(7, 7, BLACK), (6, 8, WHITE)]


def test_update_recommendation_ignores_low_confidence_change_while_thinking():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    original_board = np.zeros((15, 15), dtype=np.uint8)
    original_board[7, 7] = BLACK
    original_board[6, 8] = WHITE
    app.previous_board = original_board.copy()
    app.move_history = [(7, 7, BLACK), (6, 8, WHITE)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history)
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    cancelled = []
    applied = []
    app._cancel_recommendation = lambda: cancelled.append(True)
    app._apply_board_change = lambda board, change, own_color, sync_state=True: applied.append(
        (board.copy(), change, own_color, sync_state)
    )

    changed_stones = original_board.copy()
    changed_stones[8, 8] = BLACK
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[8, 8] = 0.30
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=changed_stones,
        confidence=confidence,
    )

    app._update_recommendation(result)
    app._update_recommendation(result)

    assert cancelled == []
    assert applied == []
    assert app.thinking_board_change_candidate is None
    assert np.array_equal(app.previous_board, original_board)


def test_update_recommendation_accepts_large_recovery_while_thinking_after_relock():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    original_board = np.zeros((15, 15), dtype=np.uint8)
    history = [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (8, 8, BLACK),
    ]
    for row, col, stone in history:
        original_board[row, col] = stone
    app.previous_board = original_board.copy()
    app.move_history = list(history)
    app.board_tracker = BoardTracker(
        app.previous_board,
        app.move_history,
        relock_after_obstructed=2,
    )
    obstructed = original_board.copy()
    obstructed[0, 0] = BLACK
    obstructed[0, 1] = WHITE
    obstructed[0, 2] = BLACK
    app.board_tracker.observe(obstructed, own_color=BLACK)
    app.board_tracker.observe(obstructed, own_color=BLACK)
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.recommendation_request_id = 12
    app.pending_recommendation = None
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.thinking_board_change_candidate = None
    app.thinking_visual_untrusted = False
    app.thinking_untrusted_reason = None
    app.thinking_board_snapshot = original_board.copy()
    app._persistent_engine = None
    app._stop_thinking_progress = lambda *_args, **_kwargs: None
    started = []

    def fake_start_recommendation(next_board, own_color, note, move_history):
        app.recommendation_request_id += 1
        app.recommendation_in_progress = True
        started.append((next_board.copy(), own_color, note, list(move_history)))

    app._start_recommendation = fake_start_recommendation

    recovered = original_board.copy()
    for row, col, stone in [
        (6, 8, WHITE),
        (8, 7, BLACK),
        (6, 7, WHITE),
        (9, 8, BLACK),
        (5, 8, WHITE),
        (9, 7, BLACK),
    ]:
        recovered[row, col] = stone
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=recovered,
        confidence=np.ones((15, 15), dtype=np.float32),
    )

    app._update_recommendation(result)
    app._update_recommendation(result)

    assert app.thinking_visual_untrusted is False
    assert app.thinking_board_change_candidate is None
    assert np.array_equal(app.previous_board, recovered)
    assert np.array_equal(app.board_tracker.committed_board, recovered)
    assert len(started) == 1
    assert np.array_equal(started[0][0], recovered)


def test_update_recommendation_accepts_mixed_resync_while_thinking_after_relock():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    original_board = np.zeros((15, 15), dtype=np.uint8)
    history = [
        (7, 7, BLACK),
        (7, 8, WHITE),
        (8, 8, BLACK),
        (8, 5, WHITE),
        (8, 6, BLACK),
        (6, 8, WHITE),
        (6, 7, BLACK),
    ]
    for row, col, stone in history:
        original_board[row, col] = stone
    app.previous_board = original_board.copy()
    app.move_history = list(history)
    app.board_tracker = BoardTracker(
        app.previous_board,
        app.move_history,
        relock_after_obstructed=2,
    )
    obstructed = original_board.copy()
    obstructed[0, 0] = BLACK
    obstructed[0, 1] = WHITE
    obstructed[0, 2] = BLACK
    app.board_tracker.observe(obstructed, own_color=BLACK)
    app.board_tracker.observe(obstructed, own_color=BLACK)
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.recommendation_request_id = 12
    app.pending_recommendation = None
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    app.thinking_board_change_candidate = None
    app.thinking_visual_untrusted = False
    app.thinking_untrusted_reason = None
    app.thinking_board_snapshot = original_board.copy()
    app._persistent_engine = None
    app._stop_thinking_progress = lambda *_args, **_kwargs: None
    started = []

    def fake_start_recommendation(next_board, own_color, note, move_history):
        app.recommendation_request_id += 1
        app.recommendation_in_progress = True
        started.append((next_board.copy(), own_color, note, list(move_history)))

    app._start_recommendation = fake_start_recommendation

    recovered = original_board.copy()
    recovered[8, 5] = 0
    recovered[8, 6] = 0
    recovered[8, 7] = WHITE
    recovered[9, 8] = BLACK
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=recovered,
        confidence=np.ones((15, 15), dtype=np.float32),
    )

    app._update_recommendation(result)
    app._update_recommendation(result)

    assert app.thinking_visual_untrusted is False
    assert app.thinking_board_change_candidate is None
    assert np.array_equal(app.previous_board, recovered)
    assert np.array_equal(app.board_tracker.committed_board, recovered)
    assert len(started) == 1
    assert np.array_equal(started[0][0], recovered)


def test_apply_board_change_updates_application_kernel_board_snapshot():
    from wuziqi_detector.game_logic import BoardChange, BoardDiff

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._init_application_kernel()
    app.previous_board = None
    app.move_history = []
    app.board_tracker = BoardTracker(stable_move_frames=1)
    app.recommended_move = None
    app.recommendation_note = ""
    app.recommendation_source = ""
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    app.auto_play_pending_move = None
    app._start_recommendation = lambda *args, **kwargs: None
    app._sync_board_tracker_from_app = lambda: None

    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    change = BoardChange(
        kind="normal_opponent_move",
        move=(7, 7),
        diff=BoardDiff(added=[(7, 7, BLACK)], removed=[]),
    )

    app._apply_board_change(board, change, WHITE)

    snapshot = app.application_kernel.state.board.current
    assert snapshot is not None
    assert snapshot.board[7, 7] == BLACK
    assert snapshot.move_history[-1] == (7, 7, BLACK)


def test_update_recommendation_marks_visual_untrusted_while_thinking_on_rejected_preview():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    original_board = np.zeros((15, 15), dtype=np.uint8)
    original_board[7, 7] = BLACK
    original_board[7, 8] = WHITE
    app.previous_board = original_board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history)
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.thinking_board_change_candidate = None
    app.thinking_visual_untrusted = False
    app.thinking_untrusted_reason = None
    app.last_state_detection_result = None
    app.candidate_moves = []
    app.engine_analysis = None

    changed_stones = original_board.copy()
    changed_stones[8, 8] = BLACK
    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[8, 8] = 0.30
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=changed_stones,
        confidence=confidence,
    )

    app._update_recommendation(result)

    assert app.thinking_visual_untrusted is True
    assert app.thinking_untrusted_reason == "low_confidence_added_stone"
    assert app.thinking_board_change_candidate is None
    assert app.recommendation_in_progress is True


def test_update_recommendation_resets_vision_lock_on_relock_while_thinking():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    original_board = np.zeros((15, 15), dtype=np.uint8)
    original_board[7, 7] = BLACK
    original_board[7, 8] = WHITE
    app.previous_board = original_board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, relock_after_obstructed=1)
    app.recommended_move = None
    app.recommendation_in_progress = True
    app.thinking_board_change_candidate = None
    app.thinking_visual_untrusted = False
    app.thinking_untrusted_reason = None
    app.last_state_detection_result = None
    app.candidate_moves = []
    app.engine_analysis = None
    app.locked_board_detection = object()

    reset_calls = []

    class FakeVisionEngine:
        def reset_lock(self):
            reset_calls.append(True)

    app.vision_engine = FakeVisionEngine()

    confidence = np.ones((15, 15), dtype=np.float32)
    confidence[8, 8] = 0.30
    altered = original_board.copy()
    altered[8, 8] = BLACK
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=altered,
        confidence=confidence,
    )

    app._update_recommendation(result)

    assert len(reset_calls) == 1


def test_finish_recommendation_ignores_result_with_pending_board_sync():
    class FakeBoolVar:
        def get(self):
            return False

    class FakeColorVar:
        def get(self):
            return "black"

    class FakeStatus:
        def __init__(self):
            self.messages = []

        def set(self, value):
            self.messages.append(value)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[6, 8] = WHITE
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (6, 8, WHITE)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history)
    app.recommended_move = None
    app.recommendation_request_id = 12
    app.recommendation_in_progress = True
    app.pending_recommendation = None
    app.match_time_used_ms = 0
    app.candidate_moves = []
    app.engine_analysis = None
    app.status_var = FakeStatus()
    app.auto_play_enabled_var = FakeBoolVar()
    app.image_bgr = None
    app.last_detection_result = None
    app._stop_thinking_progress = lambda *_args, **_kwargs: None
    app.refresh_preview = lambda: None

    changed_stones = board.copy()
    changed_stones[8, 8] = BLACK
    detection = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=changed_stones,
    )
    app._handle_detection_while_thinking(detection)
    assert app.thinking_board_change_candidate is not None

    app._finish_recommendation(
        {
            "request_id": 12,
            "move": (5, 5),
            "source": "unit",
            "status": "engine",
            "urgent_moves": [],
            "engine_move": (5, 5),
            "candidates": [(5, 5)],
            "analysis": None,
            "elapsed_ms": 100,
            "error": None,
        }
    )

    assert app.recommended_move is None
    assert app.recommendation_in_progress is False
    assert app.recommendation_source == "等待棋盘同步"
    assert app.candidate_moves == []
    assert app.engine_analysis is None


def test_finish_recommendation_holds_result_after_untrusted_visual_frame():
    class FakeBoolVar:
        def get(self):
            return True

    class FakeStatus:
        def set(self, value):
            self.value = value

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.recommendation_request_id = 12
    app.recommendation_in_progress = True
    app.pending_recommendation = None
    app.thinking_board_change_candidate = None
    app.thinking_visual_untrusted = True
    app.thinking_untrusted_reason = "low_confidence_added_stone"
    app.pending_finished_recommendation = None
    app.recommended_move = None
    app.candidate_moves = []
    app.engine_analysis = None
    app.match_time_used_ms = 0
    app.auto_play_enabled_var = FakeBoolVar()
    app.image_bgr = None
    app.last_detection_result = None
    app.status_var = FakeStatus()
    app._stop_thinking_progress = lambda *_args, **_kwargs: None
    app.refresh_preview = lambda: None
    auto_play_calls = []
    app._maybe_auto_play_recommendation = lambda result: auto_play_calls.append(result)

    result = {
        "request_id": 12,
        "move": (8, 8),
        "source": "engine",
        "status": "engine",
        "urgent_moves": [],
        "engine_move": (8, 8),
        "candidates": [],
        "analysis": None,
        "elapsed_ms": 1234,
        "error": None,
    }

    app._finish_recommendation(result)

    assert app.recommendation_in_progress is False
    assert app.pending_finished_recommendation == result
    assert app.recommended_move is None
    assert auto_play_calls == []
    assert "等待" in app.status_var.value


def test_finish_recommendation_updates_application_kernel_result():
    class FakeBoolVar:
        def get(self):
            return False

    class FakeStatus:
        def set(self, value):
            self.value = value

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._init_application_kernel()
    app.recommendation_request_id = 1
    app.application_kernel.handle(StartRecommendationCommand(reason="test"))
    app.recommendation_in_progress = True
    app.recommended_move = None
    app.recommendation_source = "无"
    app.recommendation_note = ""
    app.candidate_moves = []
    app.engine_analysis = None
    app.pending_recommendation = None
    app.pending_finished_recommendation = None
    app.thinking_visual_untrusted = False
    app.thinking_board_change_candidate = None
    app.auto_play_enabled_var = FakeBoolVar()
    app.auto_play_pending_move = None
    app.auto_played_request_id = None
    app.previous_board = np.zeros((15, 15), dtype=np.uint8)
    app.image_bgr = None
    app.last_detection_result = None
    app.status_var = FakeStatus()
    app.match_time_used_ms = 0
    app._stop_thinking_progress = lambda *args, **kwargs: None
    app.refresh_preview = lambda: None

    result = {
        "request_id": 1,
        "move": (7, 7),
        "source": "engine",
        "status": "engine",
        "urgent_moves": [],
        "engine_move": (7, 7),
        "candidates": [],
        "analysis": None,
        "elapsed_ms": 1000,
        "error": None,
    }

    app._finish_recommendation(result)

    assert app.application_kernel.state.recommendation.result.move == (7, 7)


def test_update_recommendation_accepts_held_result_when_trusted_board_matches_snapshot():
    class FakeColorVar:
        def get(self):
            return "black"

    class FakeBoolVar:
        def get(self):
            return True

    class FakeStatus:
        def __init__(self):
            self.value = ""

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_enabled_var = FakeBoolVar()
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[7, 8] = WHITE
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (7, 8, WHITE)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = None
    app.recommendation_in_progress = False
    app.thinking_board_change_candidate = None
    app.thinking_visual_untrusted = True
    app.thinking_untrusted_reason = "nearby_low_confidence"
    app.thinking_board_snapshot = board.copy()
    app.pending_finished_recommendation = {
        "request_id": 12,
        "move": (6, 8),
        "source": "engine",
        "status": "engine",
        "urgent_moves": [],
        "engine_move": (6, 8),
        "candidates": [],
        "analysis": None,
        "elapsed_ms": 1200,
        "error": None,
    }
    app.candidate_moves = []
    app.engine_analysis = None
    app.status_var = FakeStatus()
    app.image_bgr = None
    app.last_detection_result = None
    app.last_state_detection_result = None
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    app.continuous_after_id = object()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.refresh_preview = lambda: None
    app._schedule_fast_redetect = lambda: None
    clicks = []
    app._click_screen_point = lambda point: clicks.append(point)

    intersections = np.zeros((15, 15, 2), dtype=np.float32)
    intersections[6, 8] = [40, 50]
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=board.copy(),
        confidence=np.ones((15, 15), dtype=np.float32),
    )

    app._update_recommendation(result)

    assert app.pending_finished_recommendation is None
    assert app.thinking_visual_untrusted is False
    assert app.thinking_untrusted_reason is None
    assert app.recommended_move == (6, 8)
    assert clicks == [(140, 250)]


def test_update_recommendation_discards_held_result_when_trusted_board_changed_and_recomputes():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history, stable_move_frames=2)
    app.recommended_move = None
    app.recommendation_in_progress = False
    app.thinking_board_change_candidate = None
    app.thinking_visual_untrusted = True
    app.thinking_untrusted_reason = "nearby_low_confidence"
    app.thinking_board_snapshot = board.copy()
    app.pending_finished_recommendation = {
        "request_id": 12,
        "move": (6, 8),
        "source": "engine",
        "status": "engine",
        "urgent_moves": [],
        "engine_move": (6, 8),
        "candidates": [],
        "analysis": None,
        "elapsed_ms": 1200,
        "error": None,
    }
    app.candidate_moves = []
    app.engine_analysis = None
    app.last_state_detection_result = None
    started = []

    def fake_start_recommendation(next_board, own_color, note, move_history):
        app.recommendation_in_progress = True
        started.append((next_board.copy(), own_color, note, list(move_history)))

    app._start_recommendation = fake_start_recommendation

    observed = board.copy()
    observed[6, 8] = WHITE
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=observed,
        confidence=np.ones((15, 15), dtype=np.float32),
    )

    app._update_recommendation(result)
    app._update_recommendation(result)

    assert app.pending_finished_recommendation is None
    assert app.thinking_visual_untrusted is False
    assert app.recommended_move is None
    assert len(started) == 1
    assert np.array_equal(started[0][0], observed)
    assert started[0][1] == BLACK


def test_detect_loaded_image_observes_but_does_not_update_board_while_thinking(monkeypatch):
    class FakeVar:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.image_bgr = np.zeros((30, 30, 3), dtype=np.uint8)
    app.recommendation_in_progress = True
    app.recommended_move = (7, 7)
    app.recommendation_note = "thinking"
    app.recommendation_source = "thinking"
    app.candidate_moves = []
    app.engine_analysis = None
    app.own_color_var = FakeVar("white")
    app.thread_count_var = FakeVar("1")
    app.hash_mb_var = FakeVar("128")
    app.candidate_range_var = FakeVar("平衡")
    app.status_var = type("Status", (), {"set": lambda self, value: None})()
    app.update_idletasks = lambda: None
    app.refresh_preview = lambda: None
    app._set_busy = lambda busy: None
    lines = [float(2 + index * 2) for index in range(15)]
    intersections = np.array([[[x, y] for x in lines] for y in lines], dtype=np.float32)
    observed = BoardDetectionResult(
        found=True,
        horizontal_lines=lines,
        vertical_lines=lines,
        intersections=intersections,
        stones=np.zeros((15, 15), dtype=np.uint8),
    )
    monkeypatch.setattr(app_module, "detect_board", lambda image, **_kwargs: observed)
    updates = []
    app._update_recommendation = lambda result: updates.append(result)

    app._detect_loaded_image(show_busy=False)

    assert app.last_detection_result is observed
    assert updates == [observed]


def test_detect_current_image_restarts_saved_screen_region_after_stop(monkeypatch):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.image_bgr = None
    app.tracked_region_rect = (10, 20, 110, 120)
    app.tracked_region_logical_size = (1920, 1080)
    started = []
    app.start_continuous_detection = lambda: started.append(True)
    info_messages = []
    monkeypatch.setattr(app_module.messagebox, "showinfo", lambda title, message: info_messages.append((title, message)))

    app.detect_current_image()

    assert started == [True]
    assert info_messages == []


def test_save_board_quad_calibration_resets_sync_and_restarts_calibrated_tracking(tmp_path, monkeypatch):
    class FakeStatus:
        def __init__(self):
            self.messages = []

        def set(self, value):
            self.messages.append(value)

    created_vision_engines = []

    class FakeVisionEngine:
        def __init__(self):
            created_vision_engines.append(self)

    profiles_dir = tmp_path / "profiles"
    qq_dir = profiles_dir / "qq_platform"
    qq_dir.mkdir(parents=True)
    (qq_dir / "profile.json").write_text(
        """
        {
          "name": "qq_platform",
          "display_name": "QQ平台",
          "board_quad_file": "board_quad.json",
          "grid_size": 15,
          "patch_radius_ratio": 0.36,
          "black_dark_ratio_threshold": 0.42,
          "black_mean_threshold": 125.0,
          "white_bright_ratio_threshold": 0.45,
          "white_mean_threshold": 215.0,
          "obstruction_saturation": 130
        }
        """,
        encoding="utf-8",
    )
    monkeypatch.setenv("WUZIQI_BOARD_PROFILES_DIR", str(profiles_dir))
    monkeypatch.setattr(app_module, "VisionEngine", FakeVisionEngine)

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.deiconify = lambda: None
    app.lift = lambda: None
    app.status_var = FakeStatus()
    app.last_capture_scaled_rect = (100, 200, 900, 1000)
    app.current_board_profile = get_board_profile("qq_platform")
    app.tracked_region_rect = (50, 100, 450, 500)
    app.tracked_region_logical_size = (960, 540)
    app.previous_board = np.ones((15, 15), dtype=np.uint8)
    app.move_history = [(7, 7, BLACK)]
    app.board_tracker = BoardTracker(app.previous_board, app.move_history)
    app.last_detection_result = object()
    app.last_state_detection_result = object()
    app.locked_board_detection = object()
    app.auto_played_request_id = 4
    app.auto_play_pending_move = (7, 7)
    app.thinking_board_change_candidate = ("stale", 2)
    app.vision_engine = object()
    restarted = []
    app.start_continuous_detection = lambda: restarted.append(True)

    app.save_board_quad_calibration(
        [
            (500, 1000),
            (105, 205),
            (900, 210),
            (895, 995),
        ]
    )

    assert np.allclose(
        load_board_quad(qq_dir / "board_quad.json"),
        np.array(
            [
                [5, 5],
                [800, 10],
                [795, 795],
                [400, 800],
            ],
            dtype=np.float32,
        ),
    )
    assert len(created_vision_engines) == 1
    assert app.vision_engine is created_vision_engines[0]
    assert np.array_equal(app.previous_board, np.ones((15, 15), dtype=np.uint8))
    assert app.move_history == [(7, 7, BLACK)]
    assert np.array_equal(app.board_tracker.committed_board, np.ones((15, 15), dtype=np.uint8))
    assert app.locked_board_detection is None
    assert restarted == [True]


def test_detect_current_image_without_image_or_region_shows_message(monkeypatch):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.image_bgr = None
    app.tracked_region_rect = None
    app.tracked_region_logical_size = None
    info_messages = []
    monkeypatch.setattr(app_module.messagebox, "showinfo", lambda title, message: info_messages.append((title, message)))

    app.detect_current_image()

    assert info_messages == [("还没有图片", "请先打开一张五子棋棋盘图片。")]


def test_update_recommendation_restarts_thinking_for_own_turn_after_resume_no_change():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
    app.auto_play_pending_move = None
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[6, 8] = WHITE
    app.previous_board = board.copy()
    app.move_history = [(7, 7, BLACK), (6, 8, WHITE)]
    app.recommended_move = None
    app.recommendation_in_progress = False
    app.candidate_moves = []
    app.engine_analysis = None
    started = []
    app._start_recommendation = lambda next_board, own_color, note, move_history: started.append(
        (next_board.copy(), own_color, note, list(move_history))
    )
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=np.zeros((15, 15, 2), dtype=np.float32),
        stones=board.copy(),
    )

    app._update_recommendation(result)

    assert len(started) == 1
    assert started[0][1] == BLACK
    assert "当前轮到我方" in started[0][2]


def test_auto_play_clicks_existing_recommendation_when_enabled_after_finish():
    class FakeVar:
        def get(self):
            return True

    class FakeColorVar:
        def get(self):
            return "white"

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
    app.own_color_var = FakeColorVar()
    app.auto_played_request_id = None
    app.auto_play_pending_move = None
    app.continuous_after_id = object()
    app.last_capture_scaled_rect = (100, 200, 500, 600)
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = BLACK
    app.last_detection_result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=stones,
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
            self.move_histories = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.move_histories.append(move_history)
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

    assert engine.move_histories[0] == history


def test_compute_recommendation_keeps_time_margin_for_poison_checks():
    class FakeEngine:
        def __init__(self):
            self.timeouts = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.timeouts.append(timeout_ms)
            return EngineAnalysis(move=(7, 9), lines=[], candidates=[])

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    board = np.zeros((15, 15), dtype=np.uint8)
    history = [(7, 7, BLACK), (6, 6, WHITE), (8, 6, BLACK)]
    for row, col, stone in history:
        board[row, col] = stone

    app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        history,
    )

    assert 6500 <= engine.timeouts[0] <= 7000


def test_compute_recommendation_balanced_mode_uses_configured_engine_budget():
    class FakeEngine:
        def __init__(self):
            self.timeouts = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.timeouts.append(timeout_ms)
            return EngineAnalysis(move=(7, 9), lines=[], candidates=[])

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    board = np.zeros((15, 15), dtype=np.uint8)
    history = [(7, 7, BLACK), (6, 6, WHITE), (8, 6, BLACK)]
    for row, col, stone in history:
        board[row, col] = stone

    app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        history,
    )

    assert 6500 <= engine.timeouts[0] <= 7000


def test_compute_recommendation_uses_center_for_empty_black_board_without_engine():
    class FailingEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            raise AssertionError("empty black opening should not call engine")

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._get_persistent_engine = lambda _path: FailingEngine()
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    board = np.zeros((15, 15), dtype=np.uint8)

    move, source, status, urgent, engine_move, candidates, analysis = app._compute_recommendation(
        board,
        BLACK,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        [],
    )

    assert move == (7, 7)
    assert source == "opening_center"
    assert status == "opening_center"
    assert urgent == []
    assert engine_move == (7, 7)
    assert candidates == []
    assert analysis is None


def test_compute_recommendation_uses_opening_reply_for_known_counter_branch():
    class FailingEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            raise AssertionError("opening book should answer before engine analysis")

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._get_persistent_engine = lambda _path: FailingEngine()
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = _history_from_sequence("h8h9h6i10i8")
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, status, _urgent, engine_move, candidates, analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        history,
    )

    assert move == code_to_move("g8")
    assert engine_move == code_to_move("g8")
    assert status == "opening_book"
    assert candidates == []
    assert analysis is None


def test_compute_recommendation_rapfi_mode_ignores_opening_book_and_uses_engine():
    class FakeVar:
        def get(self):
            return "Rapfi 模仿"

    class FakeEngine:
        def __init__(self):
            self.calls = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append(
                {
                    "own_color": own_color,
                    "timeout_ms": timeout_ms,
                    "move_history": list(move_history or []),
                }
            )
            return EngineAnalysis(move=code_to_move("k10"), lines=[], candidates=[code_to_move("k10")])

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app.think_mode_var = FakeVar()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = _history_from_sequence("h8h9h6i10i8")
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, source, status, _urgent, engine_move, candidates, analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        history,
    )

    assert move == code_to_move("k10")
    assert source == "引擎：engine.exe"
    assert status == "engine"
    assert engine_move == code_to_move("k10")
    assert candidates == [code_to_move("k10")]
    assert analysis is not None
    assert len(engine.calls) == 1
    assert 4500 <= engine.calls[0]["timeout_ms"] <= 5000


def test_compute_recommendation_rapfi_timed_mode_gives_engine_near_judge_limit():
    class FakeVar:
        def get(self):
            return "Rapfi 限时深算"

    class FakeEngine:
        def __init__(self):
            self.calls = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append(
                {
                    "own_color": own_color,
                    "timeout_ms": timeout_ms,
                    "time_left_ms": time_left_ms,
                    "move_history": list(move_history or []),
                }
            )
            return EngineAnalysis(move=code_to_move("k10"), lines=[], candidates=[code_to_move("k10")])

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app.think_mode_var = FakeVar()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = _history_from_sequence("h8h9h6i10i8")
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, source, status, _urgent, engine_move, candidates, analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        history,
    )

    assert move == code_to_move("k10")
    assert source == "引擎：engine.exe"
    assert status == "engine"
    assert engine_move == code_to_move("k10")
    assert candidates == [code_to_move("k10")]
    assert analysis is not None
    assert len(engine.calls) == 1
    assert 17000 <= engine.calls[0]["timeout_ms"] <= 17500


def test_compute_recommendation_uses_verified_counter_book_replies():
    class FailingEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            raise AssertionError("opening book should answer before engine analysis")

    cases = [
        ("h8i9h6i10h7", "h9"),
        ("h8i9g7i10f7", "h11"),
        ("h8i9g7g9f6", "i10"),
        ("h8i9i7g9j6", "g10"),
        ("h8h9h6i10i8", "g8"),
    ]

    for prefix, reply in cases:
        app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
        app._get_persistent_engine = lambda _path: FailingEngine()
        app._recommendation_source_text = lambda status, engine_source: engine_source or status
        app.match_time_used_ms = 0

        history = _history_from_sequence(prefix)
        expected = code_to_move(reply)
        board = np.zeros((15, 15), dtype=np.uint8)
        for row, col, stone in history:
            board[row, col] = stone

        move, _source, status, _urgent, engine_move, candidates, analysis = app._compute_recommendation(
            board,
            WHITE,
            "engine.exe",
            EngineSettings(thread_num=8, hash_mb=128),
            history,
        )

        assert move == expected
        assert engine_move == expected
        assert status == "opening_book"
        assert candidates == []
        assert analysis is None


def test_compute_recommendation_skips_poisoned_opening_book_reply():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._get_persistent_engine = lambda _path: None
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0
    history = _history_from_sequence("h8")
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, status, _urgent, engine_move, candidates, analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        history,
    )

    assert move != code_to_move("g9")
    assert engine_move is None
    assert status == "fallback"
    assert candidates == []
    assert analysis is None


def test_compute_recommendation_rejects_symmetric_anti_book_engine_move(monkeypatch):
    class FakeEngine:
        def __init__(self):
            self.calls = 0

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls += 1
            if self.calls == 1:
                return EngineAnalysis(
                    move=code_to_move("h10"),
                    lines=[EngineLine(depth="1", eval_text="0", pv=[])],
                    candidates=[code_to_move("j9")],
                )
            return EngineAnalysis(
                move=code_to_move("h9"),
                lines=[EngineLine(depth="1", eval_text="0", pv=[])],
                candidates=[],
            )

    engine = FakeEngine()
    book = OpeningBook(
        anti_entries=[
            AntiBookEntry(
                prefix="h8g9g10",
                bad_move="h10",
                reason="known_loss",
                black_eval="-M44",
                source="fixture",
            )
        ]
    )
    monkeypatch.setattr("app._default_opening_book", lambda: book)
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0
    history = _history_from_sequence("h8i9i10")
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, status, _urgent, engine_move, candidates, analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        history,
    )

    assert move == code_to_move("j9")
    assert engine_move == code_to_move("j9")
    assert status == "engine"
    assert candidates == [code_to_move("j9")]
    assert analysis is not None


def test_compute_recommendation_uses_injected_file_backed_opening_book(monkeypatch):
    class FailingEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            raise AssertionError("opening book should answer before engine analysis")

    book = OpeningBook(
        entries=[
            BookEntry(
                sequence="h8i8",
                next="j8",
                color=WHITE,
                weight=100,
                source="test",
                verified=True,
            )
        ]
    )
    monkeypatch.setattr("app._default_opening_book", lambda: book)
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app._get_persistent_engine = lambda _path: FailingEngine()
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0
    history = [(7, 7, BLACK), (7, 8, WHITE)]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, status, _urgent, engine_move, candidates, analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(thread_num=8, hash_mb=128),
        history,
    )

    assert move == (7, 9)
    assert engine_move == (7, 9)
    assert status == "opening_book"
    assert candidates == []
    assert analysis is None


def test_default_opening_book_loads_counter_book_with_higher_priority(tmp_path, monkeypatch):
    main_path = tmp_path / "main_book.jsonl"
    counter_path = tmp_path / "counter_book.jsonl"
    anti_path = tmp_path / "anti_book.jsonl"
    main_path.write_text(
        '{"sequence":"h8","next":"g9","color":"white","weight":100,"source":"main","verified":true}\n',
        encoding="utf-8",
    )
    counter_path.write_text(
        '{"prefix":"h8","reply":"i9","color":"white","source":"loss_review","verified":true,"black_eval":"42"}\n',
        encoding="utf-8",
    )
    anti_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(app_module, "MAIN_BOOK_PATH", main_path)
    monkeypatch.setattr(app_module, "COUNTER_BOOK_PATH", counter_path, raising=False)
    monkeypatch.setattr(app_module, "ANTI_BOOK_PATH", anti_path)
    monkeypatch.setattr(app_module, "_OPENING_BOOK_CACHE", None)
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    assert app_module._default_opening_book().find_move(board, WHITE, [(7, 7, BLACK)]) == (6, 8)


def test_default_opening_book_loads_white_offbeat_book(tmp_path, monkeypatch):
    main_path = tmp_path / "main_book.jsonl"
    counter_path = tmp_path / "counter_book.jsonl"
    offbeat_path = tmp_path / "white_offbeat_book.jsonl"
    anti_path = tmp_path / "anti_book.jsonl"
    main_path.write_text("", encoding="utf-8")
    counter_path.write_text("", encoding="utf-8")
    offbeat_path.write_text(
        '{"prefix":"h8","reply":"j9","color":"white","weight":180,"source":"white_offbeat:test","verified":true}\n',
        encoding="utf-8",
    )
    anti_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(app_module, "MAIN_BOOK_PATH", main_path)
    monkeypatch.setattr(app_module, "COUNTER_BOOK_PATH", counter_path, raising=False)
    monkeypatch.setattr(app_module, "WHITE_OFFBEAT_BOOK_PATH", offbeat_path, raising=False)
    monkeypatch.setattr(app_module, "ANTI_BOOK_PATH", anti_path)
    monkeypatch.setattr(app_module, "_OPENING_BOOK_CACHE", None)
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    assert app_module._default_opening_book().find_move(board, WHITE, [(7, 7, BLACK)]) == code_to_move("j9")


def test_compute_recommendation_rejects_engine_move_when_opponent_sees_forced_mate():
    class FakeEngine:
        def __init__(self):
            self.calls = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append(
                {
                    "board": board.copy(),
                    "own_color": own_color,
                    "timeout_ms": timeout_ms,
                    "move_history": list(move_history or []),
                    "time_left_ms": time_left_ms,
                }
            )
            if own_color == WHITE:
                return EngineAnalysis(
                    move=(9, 3),
                    lines=[],
                    candidates=[(9, 3), (9, 5), (10, 4)],
                )
            if board[9, 3] == WHITE:
                return EngineAnalysis(
                    move=(6, 8),
                    lines=[EngineLine(depth="20-1", eval_text="+M35", pv=[(6, 8)])],
                    candidates=[(6, 8)],
                )
            return EngineAnalysis(
                move=(10, 5),
                lines=[EngineLine(depth="20-1", eval_text="636", pv=[(10, 5)])],
                candidates=[(10, 5)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
        (8, 6, BLACK),
        (8, 5, WHITE),
        (9, 2, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, _status, _urgent, engine_move, candidates, _analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(),
        history,
    )

    assert move == (9, 5)
    assert engine_move == (9, 5)
    assert candidates == [(9, 3), (9, 5), (10, 4)]
    assert engine.calls[1]["own_color"] == BLACK
    assert engine.calls[1]["board"][9, 3] == WHITE


def test_compute_recommendation_stops_poison_checks_after_safe_engine_move():
    class FakeEngine:
        def __init__(self):
            self.calls = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append(
                {
                    "board": board.copy(),
                    "own_color": own_color,
                    "move_history": list(move_history or []),
                }
            )
            if own_color == WHITE and board[9, 3] == EMPTY:
                return EngineAnalysis(
                    move=(9, 3),
                    lines=[],
                    candidates=[(9, 3), (9, 5), (10, 4)],
                )
            if own_color == BLACK and board[9, 3] == WHITE:
                return EngineAnalysis(
                    move=(10, 5),
                    lines=[EngineLine(depth="20-1", eval_text="72", pv=[(10, 5)])],
                    candidates=[(10, 5)],
                )
            if own_color == WHITE and board[9, 3] == WHITE and board[10, 5] == BLACK:
                return EngineAnalysis(
                    move=(8, 7),
                    lines=[EngineLine(depth="20-1", eval_text="48", pv=[(8, 7)])],
                    candidates=[(8, 7)],
                )
            raise AssertionError("low-risk path should not inspect non-engine candidates")

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
        (8, 6, BLACK),
        (8, 5, WHITE),
        (9, 2, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, _status, _urgent, engine_move, candidates, _analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(),
        history,
    )

    assert move == (9, 3)
    assert engine_move == (9, 3)
    assert candidates == [(9, 3), (9, 5), (10, 4)]
    assert len(engine.calls) == 3
    assert engine.calls[1]["board"][9, 3] == WHITE
    assert engine.calls[2]["board"][9, 3] == WHITE
    assert engine.calls[2]["board"][10, 5] == BLACK


def test_compute_recommendation_fast_mode_uses_single_engine_call_for_ordinary_move():
    class FakeVar:
        def get(self):
            return "快速战斗"

    class FakeEngine:
        def __init__(self):
            self.calls = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append(
                {
                    "board": board.copy(),
                    "own_color": own_color,
                    "timeout_ms": timeout_ms,
                    "move_history": list(move_history or []),
                }
            )
            if len(self.calls) > 1:
                raise AssertionError("fast mode should not run full poison/two-ply verification")
            return EngineAnalysis(
                move=(9, 3),
                lines=[EngineLine(depth="14", eval_text="42", pv=[(9, 3)])],
                candidates=[(9, 3), (9, 5), (10, 4)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app.think_mode_var = FakeVar()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
        (8, 6, BLACK),
        (8, 5, WHITE),
        (9, 2, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, source, status, urgent, engine_move, candidates, analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(),
        history,
    )

    assert move == (9, 3)
    assert source == "引擎：engine.exe"
    assert status == "engine"
    assert urgent == []
    assert engine_move == (9, 3)
    assert candidates == [(9, 3), (9, 5), (10, 4)]
    assert analysis is not None
    assert len(engine.calls) == 1
    assert 4500 <= engine.calls[0]["timeout_ms"] <= 5000


def test_compute_recommendation_expands_poison_check_when_all_engine_candidates_lose():
    class FakeEngine:
        def __init__(self):
            self.calls = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append(
                {
                    "board": board.copy(),
                    "own_color": own_color,
                    "move_history": list(move_history or []),
                }
            )
            if own_color == WHITE:
                return EngineAnalysis(move=(8, 8), lines=[], candidates=[(8, 8)])
            if board[8, 8] == WHITE:
                return EngineAnalysis(
                    move=(9, 9),
                    lines=[EngineLine(depth="18-1", eval_text="+M13", pv=[(9, 9)])],
                    candidates=[(9, 9)],
                )
            return EngineAnalysis(
                move=(7, 8),
                lines=[EngineLine(depth="18-1", eval_text="42", pv=[(7, 8)])],
                candidates=[(7, 8)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (8, 6, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, _status, _urgent, engine_move, candidates, _analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(),
        history,
    )

    assert candidates == [(8, 8)]
    assert engine_move != (8, 8)
    assert move != (8, 8)
    assert len(engine.calls) > 2


def test_compute_recommendation_uses_longest_survival_move_when_every_candidate_loses():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE:
                return EngineAnalysis(move=(8, 8), lines=[], candidates=[(8, 8), (7, 8)])
            if board[7, 8] == WHITE:
                return EngineAnalysis(
                    move=(9, 9),
                    lines=[EngineLine(depth="18-1", eval_text="+M21", pv=[(9, 9)])],
                    candidates=[(9, 9)],
                )
            return EngineAnalysis(
                move=(9, 9),
                lines=[EngineLine(depth="18-1", eval_text="+M9", pv=[(9, 9)])],
                candidates=[(9, 9)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (8, 6, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, _status, _urgent, engine_move, _candidates, _analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(),
        history,
    )

    assert engine_move == (7, 8)
    assert move == (7, 8)


def test_compute_recommendation_rejects_two_ply_trap_when_reply_forces_loss():
    class FakeEngine:
        def __init__(self):
            self.calls = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append(
                {
                    "board": board.copy(),
                    "own_color": own_color,
                    "move_history": list(move_history or []),
                }
            )
            if own_color == WHITE and board[4, 7] == EMPTY:
                return EngineAnalysis(move=(5, 10), lines=[], candidates=[(5, 10), (8, 9)])
            if own_color == BLACK and board[5, 10] == WHITE:
                return EngineAnalysis(
                    move=(4, 7),
                    lines=[EngineLine(depth="16-1", eval_text="820", pv=[(4, 7)])],
                    candidates=[(4, 7)],
                )
            if own_color == WHITE and board[5, 10] == WHITE and board[4, 7] == BLACK:
                return EngineAnalysis(
                    move=(6, 7),
                    lines=[EngineLine(depth="16-1", eval_text="-M17", pv=[(6, 7)])],
                    candidates=[(6, 7)],
                )
            if own_color == BLACK and board[8, 9] == WHITE:
                return EngineAnalysis(
                    move=(4, 7),
                    lines=[EngineLine(depth="16-1", eval_text="120", pv=[(4, 7)])],
                    candidates=[(4, 7)],
                )
            return EngineAnalysis(
                move=(6, 7),
                lines=[EngineLine(depth="16-1", eval_text="42", pv=[(6, 7)])],
                candidates=[(6, 7)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
        (8, 6, BLACK),
        (7, 5, WHITE),
        (5, 7, BLACK),
        (6, 8, WHITE),
        (6, 9, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, _status, _urgent, engine_move, _candidates, _analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(),
        history,
    )

    assert engine_move == (8, 9)
    assert move == (8, 9)
    assert any(
        call["own_color"] == WHITE
        and call["board"][5, 10] == WHITE
        and call["board"][4, 7] == BLACK
        for call in engine.calls
    )


def test_compute_recommendation_prefers_stronger_two_ply_eval_among_safe_candidates():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE and board[4, 7] == EMPTY:
                return EngineAnalysis(move=(5, 10), lines=[], candidates=[(5, 10), (8, 9)])
            if own_color == BLACK and board[5, 10] == WHITE:
                return EngineAnalysis(
                    move=(4, 7),
                    lines=[EngineLine(depth="16-1", eval_text="820", pv=[(4, 7)])],
                    candidates=[(4, 7)],
                )
            if own_color == WHITE and board[5, 10] == WHITE and board[4, 7] == BLACK:
                return EngineAnalysis(
                    move=(6, 7),
                    lines=[EngineLine(depth="16-1", eval_text="-1300", pv=[(6, 7)])],
                    candidates=[(6, 7)],
                )
            if own_color == BLACK and board[8, 9] == WHITE:
                return EngineAnalysis(
                    move=(4, 7),
                    lines=[EngineLine(depth="16-1", eval_text="120", pv=[(4, 7)])],
                    candidates=[(4, 7)],
                )
            return EngineAnalysis(
                move=(6, 7),
                lines=[EngineLine(depth="16-1", eval_text="-200", pv=[(6, 7)])],
                candidates=[(6, 7)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
        (8, 6, BLACK),
        (7, 5, WHITE),
        (5, 7, BLACK),
        (6, 8, WHITE),
        (6, 9, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, _status, _urgent, engine_move, _candidates, _analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(),
        history,
    )

    assert engine_move == (8, 9)
    assert move == (8, 9)


def test_compute_recommendation_uses_long_self_check_to_expose_hidden_loss():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE and board[5, 8] == EMPTY:
                return EngineAnalysis(move=(6, 7), lines=[], candidates=[(6, 7), (5, 8)])
            if own_color == BLACK and board[6, 7] == WHITE:
                return EngineAnalysis(
                    move=(5, 8),
                    lines=[EngineLine(depth="16-1", eval_text="642", pv=[(5, 8)])],
                    candidates=[(5, 8)],
                )
            if own_color == WHITE and board[6, 7] == WHITE and board[5, 8] == BLACK:
                eval_text = "-M36" if timeout_ms >= 7000 else "-574"
                return EngineAnalysis(
                    move=(5, 9),
                    lines=[EngineLine(depth="16-1", eval_text=eval_text, pv=[(5, 9)])],
                    candidates=[(5, 9)],
                )
            if own_color == BLACK and board[5, 8] == WHITE:
                return EngineAnalysis(
                    move=(4, 9),
                    lines=[EngineLine(depth="16-1", eval_text="645", pv=[(4, 9)])],
                    candidates=[(4, 9)],
                )
            return EngineAnalysis(
                move=(6, 7),
                lines=[EngineLine(depth="16-1", eval_text="-580", pv=[(6, 7)])],
                candidates=[(6, 7)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
        (8, 6, BLACK),
        (7, 5, WHITE),
        (5, 7, BLACK),
        (6, 8, WHITE),
        (6, 9, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    move, _source, _status, _urgent, engine_move, _candidates, _analysis = app._compute_recommendation(
        board,
        WHITE,
        "engine.exe",
        EngineSettings(),
        history,
    )

    assert engine_move == (5, 8)
    assert move == (5, 8)


def test_compute_recommendation_rechecks_final_tactical_replacement_for_poison():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE:
                return EngineAnalysis(move=(9, 5), lines=[], candidates=[(9, 5)])
            if board[9, 3] == WHITE:
                return EngineAnalysis(
                    move=(8, 2),
                    lines=[EngineLine(depth="18-1", eval_text="+M9", pv=[(8, 2)])],
                    candidates=[(8, 2)],
                )
            return EngineAnalysis(
                move=(7, 8),
                lines=[EngineLine(depth="18-1", eval_text="42", pv=[(7, 8)])],
                candidates=[(7, 8)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    engine = FakeEngine()
    app._get_persistent_engine = lambda _path: engine
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [(7, 7, BLACK), (6, 6, WHITE), (8, 6, BLACK)]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    with patch(
        "app.tactical_recommendation",
        side_effect=[
            TacticalRecommendation(move=None, status="fallback", urgent_moves=[], engine_move=None),
            TacticalRecommendation(move=(9, 3), status="threat_guard", urgent_moves=[(4, 2)], engine_move=(9, 5)),
        ],
    ):
        move, _source, _status, _urgent, engine_move, _candidates, _analysis = app._compute_recommendation(
            board,
            WHITE,
            "engine.exe",
            EngineSettings(),
            history,
        )

    assert engine_move == (9, 5)
    assert move == (9, 5)


def test_compute_recommendation_fast_mode_keeps_rapfi_move_over_threat_guard_replacement():
    class FakeVar:
        def get(self):
            return "快速战斗"

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(
                move=(9, 5),
                lines=[EngineLine(depth="14", eval_text="42", pv=[(9, 5)])],
                candidates=[(9, 5)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.think_mode_var = FakeVar()
    app._get_persistent_engine = lambda _path: FakeEngine()
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [(7, 7, BLACK), (6, 6, WHITE), (8, 6, BLACK)]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    with patch(
        "app.tactical_recommendation",
        side_effect=[
            TacticalRecommendation(move=None, status="fallback", urgent_moves=[], engine_move=None),
            TacticalRecommendation(move=(9, 3), status="threat_guard", urgent_moves=[(4, 2)], engine_move=(9, 5)),
        ],
    ):
        move, _source, status, urgent, engine_move, _candidates, _analysis = app._compute_recommendation(
            board,
            WHITE,
            "engine.exe",
            EngineSettings(),
            history,
        )

    assert engine_move == (9, 5)
    assert move == (9, 5)
    assert status == "engine"
    assert urgent == []


def test_compute_recommendation_rapfi_mode_keeps_rapfi_move_over_threat_guard_replacement():
    class FakeVar:
        def get(self):
            return "Rapfi 模仿"

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(
                move=(9, 5),
                lines=[EngineLine(depth="14", eval_text="42", pv=[(9, 5)])],
                candidates=[(9, 5)],
            )

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.think_mode_var = FakeVar()
    app._get_persistent_engine = lambda _path: FakeEngine()
    app._recommendation_source_text = lambda status, engine_source: engine_source or status
    app.match_time_used_ms = 0

    history = [(7, 7, BLACK), (6, 6, WHITE), (8, 6, BLACK)]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    with patch(
        "app.tactical_recommendation",
        side_effect=[
            TacticalRecommendation(move=None, status="fallback", urgent_moves=[], engine_move=None),
            TacticalRecommendation(move=(9, 3), status="threat_guard", urgent_moves=[(4, 2)], engine_move=(9, 5)),
        ],
    ):
        move, _source, status, urgent, engine_move, _candidates, _analysis = app._compute_recommendation(
            board,
            WHITE,
            "engine.exe",
            EngineSettings(),
            history,
        )

    assert engine_move == (9, 5)
    assert move == (9, 5)
    assert status == "engine"
    assert urgent == []


def test_engine_constants_exist_and_sane():
    from app import (
        ENGINE_THINK_TIMEOUT_MS,
        MAX_EXPANDED_POISON_CHECK_CANDIDATES,
        MAX_POISON_CHECK_CANDIDATES,
        MIN_POISON_CHECK_TIMEOUT_MS,
        POISON_CHECK_RESERVE_MS,
        SELF_CHECK_TIMEOUT_MS,
        TOTAL_THINK_BUDGET_MS,
    )

    assert MAX_POISON_CHECK_CANDIDATES >= 1
    assert MAX_EXPANDED_POISON_CHECK_CANDIDATES >= MAX_POISON_CHECK_CANDIDATES
    assert POISON_CHECK_RESERVE_MS > SELF_CHECK_TIMEOUT_MS >= MIN_POISON_CHECK_TIMEOUT_MS > 0
    assert TOTAL_THINK_BUDGET_MS >= ENGINE_THINK_TIMEOUT_MS > 0


def test_think_mode_configs_define_rapfi_fast_balanced_and_deep_modes():
    from app import DEFAULT_THINK_MODE, THINK_MODE_CONFIGS

    assert DEFAULT_THINK_MODE == "balanced"
    assert set(THINK_MODE_CONFIGS) == {"rapfi", "rapfi_timed", "fast", "balanced", "deep"}

    rapfi = THINK_MODE_CONFIGS["rapfi"]
    assert rapfi.label == "Rapfi 模仿"
    assert rapfi.engine_timeout_ms == 5000
    assert rapfi.total_budget_ms == 9000
    assert rapfi.poison_style == "none"
    assert rapfi.max_poison_candidates == 0
    assert rapfi.allow_expanded_poison_check is False

    rapfi_timed = THINK_MODE_CONFIGS["rapfi_timed"]
    assert rapfi_timed.label == "Rapfi 限时深算"
    assert rapfi_timed.engine_timeout_ms == 17500
    assert rapfi_timed.total_budget_ms == 19500
    assert rapfi_timed.poison_style == "none"
    assert rapfi_timed.max_poison_candidates == 0
    assert rapfi_timed.allow_expanded_poison_check is False

    fast = THINK_MODE_CONFIGS["fast"]
    assert fast.label == "快速战斗"
    assert fast.engine_timeout_ms == 5000
    assert fast.total_budget_ms == 9000
    assert fast.poison_style == "light"
    assert fast.max_poison_candidates == 1
    assert fast.allow_expanded_poison_check is False

    balanced = THINK_MODE_CONFIGS["balanced"]
    assert balanced.label == "稳健战斗"
    assert balanced.engine_timeout_ms == 7000
    assert balanced.total_budget_ms == 18000
    assert balanced.poison_style == "adaptive"
    assert balanced.max_poison_candidates == 3
    assert balanced.allow_expanded_poison_check is True

    deep = THINK_MODE_CONFIGS["deep"]
    assert deep.label == "深度分析"
    assert deep.engine_timeout_ms == 17000
    assert deep.total_budget_ms == 30000
    assert deep.poison_style == "full"
    assert deep.max_poison_candidates == 3
    assert deep.allow_expanded_poison_check is True


def test_think_mode_config_reads_selected_label_and_falls_back_to_balanced():
    class FakeVar:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)

    app.think_mode_var = FakeVar("快速战斗")
    assert app._think_mode_config().key == "fast"

    app.think_mode_var = FakeVar("Rapfi 限时深算")
    assert app._think_mode_config().key == "rapfi_timed"

    app.think_mode_var = FakeVar("deep")
    assert app._think_mode_config().key == "deep"

    app.think_mode_var = FakeVar("不存在")
    assert app._think_mode_config().key == "balanced"

    del app.think_mode_var
    assert app._think_mode_config().key == "balanced"


def test_start_thinking_progress_uses_selected_mode_budget():
    class FakeVar:
        def __init__(self, value=None):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.think_mode_var = FakeVar("fast")
    app.thinking_progress_var = FakeVar()
    app.thinking_status_var = FakeVar()
    app.thinking_after_id = None
    app.after = lambda _delay, callback: None
    app.recommendation_in_progress = False

    app._start_thinking_progress()

    assert app.thinking_progress_var.get() == 0
    assert "快速战斗" in app.thinking_status_var.get()
    assert "9.0s" in app.thinking_status_var.get()


class _FailureStatus:
    def __init__(self):
        self.message = ""

    def set(self, message):
        self.message = message


class _FailureColorVar:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def test_save_failure_game_writes_current_history(tmp_path):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.move_history = _history_from_sequence("j9g9")
    app.failure_games_path = tmp_path / "failure_games.jsonl"
    app.own_color_var = _FailureColorVar("white")
    app.status_var = _FailureStatus()
    app.engine_analysis = EngineAnalysis(move=None, lines=[], candidates=[])
    app.last_saved_failure_sequence = None

    saved = app._save_current_failure_game(reason="manual", source="manual")

    assert saved is True
    assert "已保存失败棋谱" in app.status_var.message


def test_save_failure_game_skips_duplicate_sequence(tmp_path):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.move_history = _history_from_sequence("j9g9")
    app.failure_games_path = tmp_path / "failure_games.jsonl"
    app.own_color_var = _FailureColorVar("white")
    app.status_var = _FailureStatus()
    app.engine_analysis = EngineAnalysis(move=None, lines=[], candidates=[])
    app.last_saved_failure_sequence = None

    assert app._save_current_failure_game(reason="manual", source="manual") is True
    assert app._save_current_failure_game(reason="manual", source="manual") is False


def test_accept_finished_recommendation_auto_saves_forced_loss(tmp_path):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.failure_games_path = tmp_path / "failure_games.jsonl"
    app.move_history = _history_from_sequence("j9g9")
    app.own_color_var = _FailureColorVar("white")
    app.status_var = _FailureStatus()
    app.last_saved_failure_sequence = None
    app._ensure_application_kernel = lambda: type(
        "Kernel",
        (),
        {"handle": lambda self, command: None},
    )()
    app._maybe_auto_play_recommendation = lambda result: None
    app.refresh_preview = lambda: None
    app.image_bgr = None
    app.last_detection_result = None
    app.no_move_recommendation_board_signature = None

    result = {
        "request_id": 1,
        "move": None,
        "source": "engine",
        "status": "forced_loss",
        "urgent_moves": [],
        "engine_move": None,
        "candidates": [],
        "analysis": EngineAnalysis(
            move=None,
            lines=[EngineLine(depth="1", eval_text="-M5", pv=[])],
            candidates=[],
        ),
        "error": None,
        "elapsed_ms": 100,
    }

    app._accept_finished_recommendation(result)

    assert app.failure_games_path.exists()


def test_open_failure_replay_viewer_reports_missing_pyside6(monkeypatch, tmp_path):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.failure_games_path = tmp_path / "failure_games.jsonl"
    app.status_var = _FailureStatus()
    launched = []

    monkeypatch.setattr(app_module, "_pyside6_import_error", lambda: "missing Qt DLL")
    monkeypatch.setattr(app_module.subprocess, "Popen", lambda command: launched.append(command))

    app._open_failure_replay_viewer()

    assert launched == []
    assert "PySide6" in app.status_var.message


def test_detect_loaded_image_logs_detection_exception(monkeypatch):
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.image_bgr = np.zeros((1, 1, 3), dtype=np.uint8)
    app.status_var = _FailureStatus()
    app.update_idletasks = lambda: None
    app.refresh_preview = lambda: None
    app._set_busy = lambda _busy: None
    app._detect_board_state = lambda _image: (_ for _ in ()).throw(RuntimeError("boom"))
    errors = []

    monkeypatch.setattr(app_module.messagebox, "showerror", lambda title, message: None)
    monkeypatch.setattr(app_module.logger, "exception", lambda *args, **kwargs: errors.append(args))

    app._detect_loaded_image(show_busy=False)

    assert errors
    assert "detection failed" in errors[0][0]
