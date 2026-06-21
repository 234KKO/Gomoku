import tkinter as tk
import ctypes
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk

from wuziqi_detector import BoardDetectionResult, UNKNOWN_STONE, detect_board, draw_detection, sample_board_state
from wuziqi_detector.board_render import compose_detection_with_trusted_board
from wuziqi_detector.board_tracker import BoardTracker
from wuziqi_detector.engine import (
    CANDIDATE_RANGES,
    ENGINE_THINK_TIMEOUT_MS,
    MATCH_BUDGET_MS,
    POISON_CHECK_TIMEOUT_MS,
    TOTAL_THINK_BUDGET_MS,
    EngineAnalysis,
    EngineSettings,
    PersistentGomocupEngine,
    apply_engine_settings_to_config_file,
    discover_engine_path,
)
from wuziqi_detector.game_logic import (
    BLACK,
    TacticalRecommendation,
    WHITE,
    classify_board_change,
    format_move,
    opponent_color,
    tactical_recommendation,
    update_move_history,
)
from wuziqi_detector.logging_utils import configure_logging
from wuziqi_detector.move_event import detect_fast_move_event
from wuziqi_detector.opening_book import (
    OpeningBook,
    load_anti_book_entries,
    load_book_entries,
    load_counter_book_entries,
)
from wuziqi_detector.screen_capture import crop_scaled_region, normalize_rect, pil_image_to_bgr, scale_rect
from wuziqi_detector.vision import VisionEngine
from wuziqi_detector.vision.manual_quad import save_board_quad

logger = logging.getLogger(__name__)

# === 鼠标常量 ===
INPUT_MOUSE = 0
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
HOVER_THEN_CLICK_DELAY_SECONDS = 0.45
MOUSE_CLICK_HOLD_SECONDS = 0.06
# ==================


class POINT(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_long),
        ("y", ctypes.c_long),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("value",)
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("value", _INPUT_UNION),
    ]

CLICK_MODE_OPTIONS = (
    ("single", "单击落子"),
    ("double", "双击落子"),
    ("hover_then_click", "先移到落点，红框后单击"),
    ("hover_then_double_click", "先移到落点，红框后双击"),
)
CLICK_MODE_LABELS = dict(CLICK_MODE_OPTIONS)
CLICK_MODE_KEYS_BY_LABEL = {label: key for key, label in CLICK_MODE_OPTIONS}
CLICK_MODE_DISPLAY_VALUES = tuple(label for _key, label in CLICK_MODE_OPTIONS)

# === 引擎 / 游戏逻辑常量（与 UI 无关，删除 UI 代码时请勿动）===
MAX_POISON_CHECK_CANDIDATES = 3
FAST_POISON_CHECK_CANDIDATES = 1
FAST_POISON_CHECK_MIN_SCORE = 0
MAX_EXPANDED_POISON_CHECK_CANDIDATES = 28
MIN_POISON_CHECK_TIMEOUT_MS = 1000
SELF_CHECK_TIMEOUT_MS = 7000
POISON_CHECK_RESERVE_MS = SELF_CHECK_TIMEOUT_MS + POISON_CHECK_TIMEOUT_MS * 2 + 1000
TOTAL_THINK_BUDGET_MS = 20000
ENGINE_THINK_TIMEOUT_MS = 17000
MATCH_BUDGET_MS = 900000
# ================================================================


@dataclass(frozen=True)
class ThinkModeConfig:
    key: str
    label: str
    engine_timeout_ms: int
    total_budget_ms: int
    poison_style: str
    max_poison_candidates: int
    allow_expanded_poison_check: bool


DEFAULT_THINK_MODE = "balanced"
THINK_MODE_CONFIGS = {
    "rapfi": ThinkModeConfig(
        key="rapfi",
        label="Rapfi 模仿",
        engine_timeout_ms=5000,
        total_budget_ms=9000,
        poison_style="none",
        max_poison_candidates=0,
        allow_expanded_poison_check=False,
    ),
    "rapfi_timed": ThinkModeConfig(
        key="rapfi_timed",
        label="Rapfi 限时深算",
        engine_timeout_ms=17500,
        total_budget_ms=19500,
        poison_style="none",
        max_poison_candidates=0,
        allow_expanded_poison_check=False,
    ),
    "fast": ThinkModeConfig(
        key="fast",
        label="快速战斗",
        engine_timeout_ms=5000,
        total_budget_ms=9000,
        poison_style="light",
        max_poison_candidates=1,
        allow_expanded_poison_check=False,
    ),
    "balanced": ThinkModeConfig(
        key="balanced",
        label="稳健战斗",
        engine_timeout_ms=7000,
        total_budget_ms=18000,
        poison_style="adaptive",
        max_poison_candidates=3,
        allow_expanded_poison_check=True,
    ),
    "deep": ThinkModeConfig(
        key="deep",
        label="深度分析",
        engine_timeout_ms=17000,
        total_budget_ms=30000,
        poison_style="full",
        max_poison_candidates=3,
        allow_expanded_poison_check=True,
    ),
}
THINK_MODE_LABELS = {config.key: config.label for config in THINK_MODE_CONFIGS.values()}
THINK_MODE_KEYS_BY_LABEL = {config.label: config.key for config in THINK_MODE_CONFIGS.values()}
THINK_MODE_DISPLAY_VALUES = tuple(config.label for config in THINK_MODE_CONFIGS.values())

# === UI / 棋盘相关常量 ===
STABLE_THINKING_CHANGE_FRAMES = 2
STABLE_BOARD_MOVE_FRAMES = 2
LEGAL_MOVE_NEIGHBOR_RADIUS = 4
VISION_LOW_CONFIDENCE_THRESHOLD = 0.55
# ==========================

BOOK_DIR = Path(__file__).resolve().parent / "data" / "books"
BOARD_QUAD_PATH = Path(__file__).resolve().parent / "data" / "vision" / "board_quad.json"
MAIN_BOOK_PATH = BOOK_DIR / "main_book.jsonl"
COUNTER_BOOK_PATH = BOOK_DIR / "counter_book.jsonl"
WHITE_OFFBEAT_BOOK_PATH = BOOK_DIR / "white_offbeat_book.jsonl"
ANTI_BOOK_PATH = BOOK_DIR / "anti_book.jsonl"
_OPENING_BOOK_CACHE: OpeningBook | None = None


def _validate_engine_constants():
    assert MAX_POISON_CHECK_CANDIDATES >= 1, "MAX_POISON_CHECK_CANDIDATES 缺失或非法"
    assert MAX_EXPANDED_POISON_CHECK_CANDIDATES >= MAX_POISON_CHECK_CANDIDATES, "常量关系异常"
    assert POISON_CHECK_RESERVE_MS > SELF_CHECK_TIMEOUT_MS >= MIN_POISON_CHECK_TIMEOUT_MS > 0, "时间常量异常"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _click_mode_key(value: str) -> str:
    if value in CLICK_MODE_LABELS:
        return value
    return CLICK_MODE_KEYS_BY_LABEL.get(value, "single")


def _click_mode_label(value: str) -> str:
    return CLICK_MODE_LABELS[_click_mode_key(value)]


def _default_opening_book() -> OpeningBook:
    global _OPENING_BOOK_CACHE
    if _OPENING_BOOK_CACHE is None:
        _OPENING_BOOK_CACHE = OpeningBook(
            entries=[
                *load_book_entries(MAIN_BOOK_PATH),
                *load_counter_book_entries(COUNTER_BOOK_PATH),
                *load_counter_book_entries(WHITE_OFFBEAT_BOOK_PATH),
            ],
            anti_entries=load_anti_book_entries(ANTI_BOOK_PATH),
        )
    return _OPENING_BOOK_CACHE


def format_move_sequence(moves, limit=5, separator=" -> "):
    shown = list(moves[:limit])
    text = separator.join(format_move(move) for move in shown)
    if len(moves) > limit:
        text += " ..."
    return text or "无"


def format_analysis_summary(analysis: EngineAnalysis | None) -> str:
    if analysis is None:
        return ""

    parts: list[str] = []
    if analysis.lines:
        latest = analysis.lines[0]
        parts.append(f"评估：{latest.eval_text}（深度 {latest.depth}）")
        if latest.pv:
            parts.append(f"主变：{format_move_sequence(latest.pv, limit=6)}")
    if analysis.candidates:
        parts.append(f"候选：{format_move_sequence(analysis.candidates, limit=5, separator='  ')}")
    return "\n".join(parts)


def screen_point_for_board_move(result, move, capture_scaled_rect):
    if result is None or move is None or capture_scaled_rect is None:
        return None
    if not result.found or result.intersections is None:
        return None

    row, col = move
    if not (0 <= row < result.intersections.shape[0] and 0 <= col < result.intersections.shape[1]):
        return None

    left, top, _right, _bottom = capture_scaled_rect
    x, y = result.intersections[row, col]
    return int(round(left + float(x))), int(round(top + float(y)))


def _ordered_poison_check_candidates(board, engine_move, candidates):
    ordered: list[tuple[int, int]] = []
    for move in [engine_move, *(candidates or [])]:
        if move is None or move in ordered:
            continue
        row, col = move
        if 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == 0:
            ordered.append(move)
        if len(ordered) >= MAX_POISON_CHECK_CANDIDATES:
            break
    return ordered


def _limit_moves(moves, limit):
    if limit is None:
        return moves
    return moves[: max(0, limit)]


def _expanded_poison_check_candidates(board, excluded_moves):
    occupied = np.argwhere(board != 0)
    if occupied.size == 0:
        return []

    candidates: set[tuple[int, int]] = set()
    for row, col in occupied:
        row = int(row)
        col = int(col)
        for delta_row in range(-2, 3):
            for delta_col in range(-2, 3):
                next_row = row + delta_row
                next_col = col + delta_col
                if 0 <= next_row < board.shape[0] and 0 <= next_col < board.shape[1]:
                    move = (next_row, next_col)
                    if board[move] == 0 and move not in excluded_moves:
                        candidates.add(move)

    center = (board.shape[0] // 2, board.shape[1] // 2)

    def score(move):
        row, col = move
        return (
            (row - center[0]) ** 2 + (col - center[1]) ** 2,
            row * board.shape[1] + col,
        )

    return sorted(candidates, key=score)[:MAX_EXPANDED_POISON_CHECK_CANDIDATES]


def _append_move_history(move_history, move, color):
    if move_history is None:
        return None
    return [*move_history, (move[0], move[1], color)]


def _analysis_shows_forced_mate(analysis: EngineAnalysis | None) -> bool:
    if analysis is None:
        return False
    return any(line.eval_text.strip().upper().startswith("+M") for line in analysis.lines)


def _analysis_shows_forced_loss(analysis: EngineAnalysis | None) -> bool:
    if analysis is None:
        return False
    return any(line.eval_text.strip().upper().startswith("-M") for line in analysis.lines)


def _forced_mate_distance(analysis: EngineAnalysis | None) -> int | None:
    if analysis is None:
        return None
    for line in analysis.lines:
        eval_text = line.eval_text.strip().upper()
        if not eval_text.startswith("+M"):
            continue
        distance_text = eval_text[2:]
        return int(distance_text) if distance_text.isdigit() else 0
    return None


def _forced_loss_distance(analysis: EngineAnalysis | None) -> int | None:
    if analysis is None:
        return None
    for line in analysis.lines:
        eval_text = line.eval_text.strip().upper()
        if not eval_text.startswith("-M"):
            continue
        distance_text = eval_text[2:]
        return int(distance_text) if distance_text.isdigit() else 0
    return None


def _longest_survival_candidate(survival_candidates):
    if not survival_candidates:
        return None
    return max(survival_candidates, key=lambda item: item[1])


def _longest_survival_move(survival_candidates):
    selected = _longest_survival_candidate(survival_candidates)
    return selected[0] if selected is not None else None


def _latest_eval_text(analysis: EngineAnalysis | None) -> str | None:
    if analysis is None or not analysis.lines:
        return None
    return analysis.lines[0].eval_text


def _analysis_eval_score(analysis: EngineAnalysis | None) -> int | None:
    eval_text = _latest_eval_text(analysis)
    if eval_text is None:
        return None

    text = eval_text.strip().upper()
    if text.startswith("+M"):
        distance = _forced_mate_distance(analysis) or 0
        return 1_000_000 - distance
    if text.startswith("-M"):
        distance = _forced_loss_distance(analysis) or 0
        return -1_000_000 + distance

    try:
        return int(float(text))
    except ValueError:
        return None


def _best_safe_candidate(safe_candidates):
    if not safe_candidates:
        return None
    return max(
        safe_candidates,
        key=lambda item: (
            item[1] is not None,
            item[1] if item[1] is not None else -1_000_000,
            -item[2],
        ),
    )


def _analysis_best_move(analysis: EngineAnalysis | None) -> tuple[int, int] | None:
    if analysis is None:
        return None
    if analysis.move is not None:
        return analysis.move
    for line in analysis.lines:
        if line.pv:
            return line.pv[0]
    return analysis.candidates[0] if analysis.candidates else None


def _is_empty_board_point(board, move: tuple[int, int] | None) -> bool:
    if move is None:
        return False
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == 0


def _opening_book_move(board, own_color, move_history) -> tuple[int, int] | None:
    if not move_history:
        return None
    move = _default_opening_book().find_move(board, own_color, move_history)
    if _is_empty_board_point(board, move):
        return move
    return None


def _anti_book_blocks_move(move_history, move: tuple[int, int] | None) -> bool:
    if not move_history or move is None:
        return False
    return _default_opening_book().is_anti_move(move_history, move)


def _activate_window_at_point(user32, x, y):
    if not hasattr(user32, "WindowFromPoint") or not hasattr(user32, "SetForegroundWindow"):
        return False
    try:
        hwnd = user32.WindowFromPoint(POINT(int(x), int(y)))
        if not hwnd:
            return False
        return bool(user32.SetForegroundWindow(hwnd))
    except Exception as exc:
        logger.debug("activate target window failed: %s", exc)
        return False


def _send_mouse_button_event(user32, flag):
    if hasattr(user32, "SendInput"):
        try:
            input_event = INPUT()
            input_event.type = INPUT_MOUSE
            input_event.mi = MOUSEINPUT(0, 0, 0, flag, 0, None)
            sent = user32.SendInput(1, ctypes.byref(input_event), ctypes.sizeof(INPUT))
            if sent == 1:
                return True
            logger.debug("SendInput sent unexpected count=%s flag=%s", sent, flag)
        except Exception as exc:
            logger.debug("SendInput failed flag=%s error=%s", flag, exc)

    if not hasattr(user32, "mouse_event"):
        return False
    user32.mouse_event(flag, 0, 0, 0, 0)
    return True


def click_screen_point(point, double_click=False, hover_then_click=False):
    if point is None:
        return False
    x, y = point
    if os.name != "nt":
        return False
    user32 = ctypes.windll.user32
    if hover_then_click:
        activated = _activate_window_at_point(user32, x, y)
        logger.info("auto click target window activation point=%s activated=%s", point, activated)
    user32.SetCursorPos(int(x), int(y))
    if hover_then_click:
        time.sleep(HOVER_THEN_CLICK_DELAY_SECONDS)
    if not _send_mouse_button_event(user32, MOUSEEVENTF_LEFTDOWN):
        return False
    time.sleep(MOUSE_CLICK_HOLD_SECONDS)
    if not _send_mouse_button_event(user32, MOUSEEVENTF_LEFTUP):
        return False
    if double_click:
        if not _send_mouse_button_event(user32, MOUSEEVENTF_LEFTDOWN):
            return False
        time.sleep(MOUSE_CLICK_HOLD_SECONDS)
        if not _send_mouse_button_event(user32, MOUSEEVENTF_LEFTUP):
            return False
    return True


def enable_windows_dpi_awareness():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class ScreenSelectionOverlay(tk.Toplevel):
    def __init__(self, parent, on_selected):
        super().__init__(parent)
        self.parent = parent
        self.on_selected = on_selected
        self.start = None
        self.rect_id = None

        self.attributes("-fullscreen", True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.28)
        self.configure(cursor="crosshair", bg="black")

        self.canvas = tk.Canvas(self, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            self.winfo_screenwidth() // 2,
            40,
            text="拖拽框选五子棋棋盘区域，按 Esc 取消",
            fill="white",
            font=("Microsoft YaHei UI", 18, "bold"),
        )

        self.bind("<Escape>", lambda _event: self.destroy())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.focus_force()

    def _on_press(self, event):
        self.start = (event.x_root, event.y_root)
        self.rect_id = self.canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#32d583",
            width=3,
        )

    def _on_drag(self, event):
        if self.rect_id is None:
            return
        start_x = self.start[0] - self.winfo_rootx()
        start_y = self.start[1] - self.winfo_rooty()
        self.canvas.coords(self.rect_id, start_x, start_y, event.x, event.y)

    def _on_release(self, event):
        if self.start is None:
            self.destroy()
            return

        rect = normalize_rect(self.start, (event.x_root, event.y_root), min_size=30)
        self.destroy()
        if rect is not None:
            self.parent.after(120, lambda: self.on_selected(rect))


class BoardQuadCalibrationOverlay(tk.Toplevel):
    def __init__(self, parent, on_selected):
        super().__init__(parent)
        self.parent = parent
        self.on_selected = on_selected
        self.points: list[tuple[int, int]] = []
        self.marker_ids: list[int] = []
        self.line_ids: list[int] = []

        self.attributes("-fullscreen", True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.32)
        self.configure(cursor="crosshair", bg="black")

        self.canvas = tk.Canvas(self, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.prompt_id = self.canvas.create_text(
            self.winfo_screenwidth() // 2,
            40,
            text="依次点击棋盘四角，按 Esc 取消",
            fill="white",
            font=("Microsoft YaHei UI", 18, "bold"),
        )

        self.bind("<Escape>", lambda _event: self.destroy())
        self.canvas.bind("<Button-1>", self._on_click)
        self.focus_force()

    def _on_click(self, event):
        if len(self.points) >= 4:
            return
        screen_point = (int(event.x_root), int(event.y_root))
        self.points.append(screen_point)

        radius = 6
        marker_id = self.canvas.create_oval(
            event.x - radius,
            event.y - radius,
            event.x + radius,
            event.y + radius,
            outline="#32d583",
            fill="#32d583",
            width=2,
        )
        self.marker_ids.append(marker_id)
        self.canvas.create_text(
            event.x + 14,
            event.y - 14,
            text=str(len(self.points)),
            fill="white",
            font=("Microsoft YaHei UI", 12, "bold"),
        )

        if len(self.points) > 1:
            previous_x = self.points[-2][0] - self.winfo_rootx()
            previous_y = self.points[-2][1] - self.winfo_rooty()
            line_id = self.canvas.create_line(
                previous_x,
                previous_y,
                event.x,
                event.y,
                fill="#32d583",
                width=3,
            )
            self.line_ids.append(line_id)

        remaining = 4 - len(self.points)
        if remaining:
            self.canvas.itemconfigure(self.prompt_id, text=f"继续点击剩余 {remaining} 个角，按 Esc 取消")
            return

        self.destroy()
        self.parent.after(120, lambda: self.on_selected(list(self.points)))


class WuziqiDetectorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("五子棋棋盘检测")
        self.geometry("1180x760")
        self.minsize(960, 620)

        _validate_engine_constants()

        self.image_bgr = None
        self.result_image_bgr = None
        self.last_detection_result = None
        self.last_state_detection_result = None
        self.locked_board_detection = None
        self.board_tracker = BoardTracker(stable_move_frames=STABLE_BOARD_MOVE_FRAMES)
        self.vision_engine = VisionEngine()
        self.preview_ref = None
        self.last_selection_screen_size = None
        self.tracked_region_rect = None
        self.tracked_region_logical_size = None
        self.last_capture_scaled_rect = None
        self.continuous_after_id = None
        self.continuous_interval_ms = 300
        self.auto_played_request_id = None
        self.auto_play_pending_move = None
        self.previous_board = None
        self.move_history = []
        self.engine_path = None
        self.recommended_move = None
        self.recommendation_source = "无"
        self.recommendation_note = "等待棋盘检测"
        self.recommendation_in_progress = False
        self.recommendation_request_id = 0
        self.pending_recommendation = None
        self._init_thinking_visual_trust_state()
        self.thinking_board_change_candidate = None
        self.recommendation_results = queue.Queue()
        self.candidate_moves: list[tuple[int, int]] = []
        self.engine_analysis: EngineAnalysis | None = None
        self._persistent_engine: PersistentGomocupEngine | None = None
        self.match_time_used_ms = 0
        self.thinking_after_id = None
        self.thinking_started_at = None
        self.thinking_progress_var = tk.DoubleVar(value=0)
        self.thinking_status_var = tk.StringVar(value="思考：空闲")
        default_threads = min(8, max(1, os.cpu_count() or 1))
        self.thread_count_var = tk.IntVar(value=default_threads)
        self.hash_mb_var = tk.StringVar(value="128")
        self.candidate_range_var = tk.StringVar(value="三圈半（推荐）")
        self.own_color_var = tk.StringVar(value="white")
        self.auto_play_enabled_var = tk.BooleanVar(value=True)
        self.show_result = tk.BooleanVar(value=True)
        self.click_mode_var = tk.StringVar(value="single")
        self.click_mode_display_var = tk.StringVar(value=_click_mode_label(self.click_mode_var.get()))
        self.think_mode_var = tk.StringVar(value=DEFAULT_THINK_MODE)
        self.think_mode_display_var = tk.StringVar(value=THINK_MODE_CONFIGS[DEFAULT_THINK_MODE].label)
        self.status_var = tk.StringVar(value="请选择一张五子棋棋盘图片。")

        self._build_ui()
        self.auto_load_engine()
        self.after(100, self._poll_recommendation_results)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _init_thinking_visual_trust_state(self):
        self.thinking_visual_untrusted = False
        self.thinking_untrusted_reason = None
        self.pending_finished_recommendation = None
        self.thinking_board_snapshot = None

    def _mark_thinking_visual_untrusted(self, reason):
        self.thinking_visual_untrusted = True
        self.thinking_untrusted_reason = reason or "untrusted_board_observation"

    def _clear_thinking_visual_trust_state(self):
        self.thinking_visual_untrusted = False
        self.thinking_untrusted_reason = None
        self.pending_finished_recommendation = None
        self.thinking_board_snapshot = None

    def _build_ui(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(self, padding=18)
        sidebar.grid(row=0, column=0, sticky="ns")

        title = ttk.Label(sidebar, text="五子棋检测", font=("Microsoft YaHei UI", 18, "bold"))
        title.grid(row=0, column=0, sticky="w", pady=(0, 16))

        self.open_button = ttk.Button(sidebar, text="打开图片", command=self.open_image)
        self.open_button.grid(row=1, column=0, sticky="ew", pady=4)
        self.select_button = ttk.Button(sidebar, text="框选屏幕区域", command=self.select_screen_region)
        self.select_button.grid(row=2, column=0, sticky="ew", pady=4)
        self.detect_button = ttk.Button(sidebar, text="开始检测", command=self.detect_current_image)
        self.detect_button.grid(row=3, column=0, sticky="ew", pady=4)
        self.stop_button = ttk.Button(sidebar, text="停止持续检测", command=self.stop_continuous_detection, state="disabled")
        self.stop_button.grid(row=4, column=0, sticky="ew", pady=4)
        self.engine_button = ttk.Button(sidebar, text="选择引擎", command=self.choose_engine)
        self.engine_button.grid(row=5, column=0, sticky="ew", pady=4)
        self.rethink_button = ttk.Button(sidebar, text="重新思考", command=self._on_rethink_clicked)
        self.rethink_button.grid(row=6, column=0, sticky="ew", pady=4)
        ttk.Label(sidebar, text="我方颜色").grid(row=7, column=0, sticky="w", pady=(12, 2))
        self.color_box = ttk.Combobox(
            sidebar,
            textvariable=self.own_color_var,
            values=("white", "black"),
            state="readonly",
            width=12,
        )
        self.color_box.grid(row=8, column=0, sticky="ew", pady=4)
        self.color_box.bind("<<ComboboxSelected>>", lambda _event: self.on_color_changed())

        thinking_frame = ttk.LabelFrame(sidebar, text="思考状态", padding=(10, 8))
        thinking_frame.grid(row=9, column=0, sticky="ew", pady=(10, 4))
        thinking_frame.columnconfigure(0, weight=1)

        self.thinking_progress = ttk.Progressbar(
            thinking_frame,
            variable=self.thinking_progress_var,
            maximum=TOTAL_THINK_BUDGET_MS,
            mode="determinate",
        )
        self.thinking_progress.grid(row=0, column=0, sticky="ew", pady=(2, 2))
        ttk.Label(thinking_frame, textvariable=self.thinking_status_var, wraplength=205).grid(
            row=1,
            column=0,
            sticky="w",
        )

        self.settings_button = ttk.Button(sidebar, text="设置", command=self._open_settings_dialog)
        self.settings_button.grid(row=10, column=0, sticky="ew", pady=(8, 4))

        ttk.Separator(sidebar).grid(row=12, column=0, sticky="ew", pady=14)

        notes = (
            "算法流程：\n"
            "1. 灰度化与直方图均衡\n"
            "2. 高斯滤波与 Canny 边缘\n"
            "3. 霍夫直线检测\n"
            "4. 横纵线聚类成 15x15\n"
            "5. 计算交点并绘制结果"
        )
        ttk.Label(sidebar, text=notes, justify="left", wraplength=220).grid(row=13, column=0, sticky="w")

        ttk.Separator(sidebar).grid(row=14, column=0, sticky="ew", pady=14)
        ttk.Label(sidebar, textvariable=self.status_var, justify="left", wraplength=230).grid(row=15, column=0, sticky="w")

        preview_frame = ttk.Frame(self, padding=(0, 18, 18, 18))
        preview_frame.grid(row=0, column=1, sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(preview_frame, anchor="center")
        self.preview_label.grid(row=0, column=0, sticky="nsew")
        self.preview_label.bind("<Configure>", lambda _event: self.refresh_preview())

    def open_image(self):
        file_path = filedialog.askopenfilename(
            title="选择棋盘图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("所有文件", "*.*"),
            ],
        )
        if not file_path:
            return

        image = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)

        if image is None:
            messagebox.showerror("读取失败", "无法读取这张图片，请换一张常见格式的图片。")
            return

        self.image_bgr = image
        self.result_image_bgr = None
        self.engine_analysis = None
        self.last_capture_scaled_rect = None
        self.last_state_detection_result = None
        self.locked_board_detection = None
        self._reset_board_tracker()
        self.auto_played_request_id = None
        self.auto_play_pending_move = None
        self.thinking_board_change_candidate = None
        self._clear_thinking_visual_trust_state()
        self.move_history = []
        logger.info("opened image path=%s shape=%s", file_path, image.shape)
        self.status_var.set(f"已打开：{Path(file_path).name}\n点击“开始检测”查看结果。")
        self.refresh_preview()

    def detect_current_image(self):
        if self.image_bgr is None:
            if self.tracked_region_rect is not None and self.tracked_region_logical_size is not None:
                self.start_continuous_detection()
                return
            messagebox.showinfo("还没有图片", "请先打开一张五子棋棋盘图片。")
            return

        self._detect_loaded_image(show_busy=True)

    def _detect_loaded_image(self, show_busy):
        self.status_var.set("正在检测，请稍等...")
        if show_busy:
            self._set_busy(True)
        self.update_idletasks()

        try:
            start_time = time.perf_counter()
            result = self._detect_board_state(self.image_bgr)
            self.last_detection_result = result
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.debug(
                "ui detection completed found=%s method=%s elapsed_ms=%.2f horizontal_count=%s vertical_count=%s",
                result.found,
                result.method,
                elapsed_ms,
                len(result.horizontal_lines),
                len(result.vertical_lines),
            )
            self._update_recommendation(result)
            self.result_image_bgr = self._build_result_preview(result)

            if result.found:
                point_count = (
                    result.intersections.reshape(-1, 2).shape[0]
                    if result.intersections is not None
                    else 0
                )
                black_count = int((result.stones == 1).sum()) if result.stones is not None else 0
                white_count = int((result.stones == 2).sum()) if result.stones is not None else 0
                black_positions = np.argwhere(result.stones == 1).tolist() if result.stones is not None else []
                white_positions = np.argwhere(result.stones == 2).tolist() if result.stones is not None else []
                logger.debug(
                    "ui stones black_count=%s white_count=%s black_positions=%s white_positions=%s",
                    black_count,
                    white_count,
                    black_positions,
                    white_positions,
                )
                self.status_var.set(
                    f"检测成功\n方法：{result.method}\n横线：{len(result.horizontal_lines)} 条\n"
                    f"竖线：{len(result.vertical_lines)} 条\n交点：{point_count} 个\n"
                    f"黑棋：{black_count} 个\n白棋：{white_count} 个\n"
                    f"我方：{self._own_color_text()}\n"
                    f"状态：{self.recommendation_note}\n"
                    f"推荐落点：{format_move(self.recommended_move)}\n"
                    f"推荐来源：{self.recommendation_source}\n"
                    f"思考预算：{TOTAL_THINK_BUDGET_MS // 1000}s（引擎最多 {ENGINE_THINK_TIMEOUT_MS // 1000}s）\n"
                    f"线程/Hash：{self._engine_settings().thread_num} / {self._engine_settings().hash_mb}MB"
                    + (f"\n{format_analysis_summary(self.engine_analysis)}" if self.engine_analysis else "")
                )
            else:
                self.status_var.set(
                    f"未检测到完整 15x15 棋盘\n横线候选：{len(result.horizontal_lines)} 条\n"
                    f"竖线候选：{len(result.vertical_lines)} 条\n建议使用光照均匀、棋盘占画面较大的图片。"
                )
        except Exception as exc:
            messagebox.showerror("检测失败", f"检测过程中发生错误：{exc}")
            self.status_var.set("检测失败，请查看图片或重新框选区域。")
        finally:
            if show_busy:
                self._set_busy(False)
            self.refresh_preview()

    def _detect_board_state(self, image):
        vision_engine = self.__dict__.get("vision_engine")
        if vision_engine is not None:
            return self._observation_to_detection_result(vision_engine.observe(image))

        if self.__dict__.get("locked_board_detection") is not None:
            result = sample_board_state(image, self.locked_board_detection)
            if result.found:
                return result
            logger.info("locked board sampling failed; falling back to full detection")

        result = detect_board(image)
        if result.found:
            self.locked_board_detection = result
        return result

    def _observation_to_detection_result(self, observation):
        confidence = getattr(observation, "confidence", None)
        unknown_mask = getattr(observation, "unknown_mask", None)
        intersections = getattr(observation, "intersections", None)
        horizontal_lines = getattr(observation, "horizontal_lines", None)
        vertical_lines = getattr(observation, "vertical_lines", None)
        method = getattr(observation, "method", None) or getattr(observation, "source", "vision")
        return BoardDetectionResult(
            found=observation.found,
            horizontal_lines=list(horizontal_lines) if horizontal_lines is not None else [],
            vertical_lines=list(vertical_lines) if vertical_lines is not None else [],
            intersections=intersections.copy() if intersections is not None else None,
            debug_edges=getattr(observation, "debug_image", None),
            method=method,
            stones=observation.stones.copy() if observation.stones is not None else None,
            confidence=confidence.copy() if confidence is not None else None,
            unknown_mask=unknown_mask.copy() if unknown_mask is not None else None,
        )

    def _build_result_preview(self, result):
        detection_preview = draw_detection(
            self.image_bgr,
            result,
            self.recommended_move,
            self.candidate_moves,
        )
        tracker = self.__dict__.get("board_tracker")
        trusted_board = getattr(tracker, "committed_board", None)
        if trusted_board is None:
            trusted_board = self.__dict__.get("previous_board")
        return compose_detection_with_trusted_board(
            detection_preview,
            trusted_board,
            observation=getattr(result, "stones", None),
            recommended_move=self.recommended_move,
            candidate_moves=self.candidate_moves,
        )

    def _merge_unknown_stones(self, stones):
        board = stones.copy()
        unknown_mask = board == UNKNOWN_STONE
        if not np.any(unknown_mask):
            return board
        previous = self.__dict__.get("previous_board")
        if previous is not None and previous.shape == board.shape:
            board[unknown_mask] = previous[unknown_mask]
        else:
            board[unknown_mask] = 0
        logger.info("merged unknown sampled points count=%s", int(np.count_nonzero(unknown_mask)))
        return board

    def _state_detection_result(self, result, board):
        return type(result)(
            found=result.found,
            horizontal_lines=result.horizontal_lines,
            vertical_lines=result.vertical_lines,
            intersections=result.intersections,
            debug_edges=result.debug_edges,
            method=result.method,
            stones=board.copy(),
            confidence=getattr(result, "confidence", None),
            unknown_mask=getattr(result, "unknown_mask", None),
        )

    def _log_auto_play_sync_tracker(self, stage, result, tracker_update):
        confidence = getattr(result, "confidence", None)
        low_confidence_count = 0
        if confidence is not None:
            confidence = np.asarray(confidence, dtype=np.float32)
            if confidence.size:
                low_confidence_count = int(np.count_nonzero(confidence < VISION_LOW_CONFIDENCE_THRESHOLD))
        unknown_mask = getattr(result, "unknown_mask", None)
        unknown_count = 0
        if unknown_mask is not None:
            unknown_count = int(np.count_nonzero(unknown_mask))
        logger.info(
            "auto_play_sync tracker stage=%s thinking=%s pending_move=%s recommended_move=%s accepted=%s reason=%s relock=%s change=%s move=%s added=%s removed=%s unknown_count=%s low_confidence_count=%s",
            stage,
            self.__dict__.get("recommendation_in_progress"),
            self.__dict__.get("auto_play_pending_move"),
            self.__dict__.get("recommended_move"),
            tracker_update.accepted,
            tracker_update.reason,
            tracker_update.relock_requested,
            tracker_update.change.kind,
            tracker_update.change.move,
            tracker_update.change.diff.added,
            tracker_update.change.diff.removed,
            unknown_count,
            low_confidence_count,
        )

    def _reset_board_tracker(self):
        self.board_tracker = BoardTracker(stable_move_frames=STABLE_BOARD_MOVE_FRAMES)

    def _current_board_tracker(self):
        tracker = self.__dict__.get("board_tracker")
        if tracker is None:
            tracker = BoardTracker(
                self.__dict__.get("previous_board"),
                self.__dict__.get("move_history", []),
                stable_move_frames=STABLE_BOARD_MOVE_FRAMES,
            )
            self.board_tracker = tracker
        return tracker

    def _sync_board_tracker_from_app(self):
        self.board_tracker = BoardTracker(
            self.__dict__.get("previous_board"),
            self.__dict__.get("move_history", []),
            stable_move_frames=STABLE_BOARD_MOVE_FRAMES,
        )

    def _reset_vision_lock(self):
        vision_engine = self.__dict__.get("vision_engine")
        if hasattr(vision_engine, "reset_lock"):
            vision_engine.reset_lock()

    def select_screen_region(self):
        self.stop_continuous_detection()
        self.previous_board = None
        self.move_history = []
        self.match_time_used_ms = 0
        self.recommended_move = None
        self.recommendation_source = "无"
        self.recommendation_note = "等待棋盘检测"
        self.candidate_moves = []
        self.engine_analysis = None
        self.last_capture_scaled_rect = None
        self.last_state_detection_result = None
        self.locked_board_detection = None
        self._reset_board_tracker()
        self.auto_played_request_id = None
        self.auto_play_pending_move = None
        self.thinking_board_change_candidate = None
        self._clear_thinking_visual_trust_state()
        self.status_var.set("请在屏幕上拖拽框选五子棋棋盘区域。")
        self.iconify()
        self.after(250, self._open_screen_selection_overlay)

    def _open_screen_selection_overlay(self):
        self.last_selection_screen_size = (self.winfo_screenwidth(), self.winfo_screenheight())
        ScreenSelectionOverlay(self, self.capture_selected_region)

    def capture_selected_region(self, rect):
        self.deiconify()
        self.lift()
        self.tracked_region_rect = rect
        self.tracked_region_logical_size = self.last_selection_screen_size
        self.start_continuous_detection()

    def start_board_quad_calibration(self):
        self.stop_continuous_detection()
        self.status_var.set("请依次点击棋盘四角。")
        self.iconify()
        self.after(250, self._open_board_quad_calibration_overlay)

    def _open_board_quad_calibration_overlay(self):
        BoardQuadCalibrationOverlay(self, self.save_board_quad_calibration)

    def save_board_quad_calibration(self, screen_points):
        self.deiconify()
        self.lift()
        quad = np.asarray(screen_points, dtype=np.float32)
        scaled_rect = self.__dict__.get("last_capture_scaled_rect")
        if scaled_rect is not None:
            left, top, _right, _bottom = scaled_rect
            quad = quad - np.array([left, top], dtype=np.float32)

        save_board_quad(BOARD_QUAD_PATH, quad)
        self.vision_engine = VisionEngine()
        self.locked_board_detection = None
        self.last_detection_result = None
        self.last_state_detection_result = None
        logger.info("board quad calibration saved path=%s quad=%s", BOARD_QUAD_PATH, quad.tolist())
        self.status_var.set(f"已保存棋盘四角标定：{BOARD_QUAD_PATH}")
        if self.__dict__.get("tracked_region_rect") is not None:
            self.start_continuous_detection()

    def capture_tracked_region(self):
        if self.tracked_region_rect is None or self.tracked_region_logical_size is None:
            return False

        try:
            full_screenshot = ImageGrab.grab(all_screens=True)
        except Exception as exc:
            messagebox.showerror("截图失败", f"无法截取屏幕区域：{exc}")
            self.stop_continuous_detection()
            return False

        screenshot, scaled_rect = crop_scaled_region(
            full_screenshot,
            self.tracked_region_rect,
            self.tracked_region_logical_size,
        )
        logger.debug(
            "screen captured logical_rect=%s logical_size=%s physical_size=%s scaled_rect=%s crop_size=%s",
            self.tracked_region_rect,
            self.tracked_region_logical_size,
            full_screenshot.size,
            scaled_rect,
            screenshot.size,
        )
        self.image_bgr = pil_image_to_bgr(screenshot)
        self.result_image_bgr = None
        self.last_capture_scaled_rect = scaled_rect
        left, top, right, bottom = scaled_rect
        self.status_var.set(f"持续检测中：{right - left} x {bottom - top}")
        return True

    def start_continuous_detection(self):
        if self.continuous_after_id is not None:
            self.after_cancel(self.continuous_after_id)
            self.continuous_after_id = None
        self.stop_button.configure(state="normal")
        self.status_var.set("已保存棋盘区域，开始持续检测...")
        logger.info(
            "continuous detection started rect=%s logical_size=%s interval_ms=%s",
            self.tracked_region_rect,
            self.tracked_region_logical_size,
            self.continuous_interval_ms,
        )
        self._run_continuous_detection()

    def _run_continuous_detection(self):
        if self.tracked_region_rect is None:
            self.stop_continuous_detection()
            return
        if self.capture_tracked_region():
            self._detect_loaded_image(show_busy=False)
            self.continuous_after_id = self.after(self.continuous_interval_ms, self._run_continuous_detection)

    def stop_continuous_detection(self):
        if self.continuous_after_id is not None:
            self.after_cancel(self.continuous_after_id)
            self.continuous_after_id = None
        if hasattr(self, "stop_button"):
            self.stop_button.configure(state="disabled")
        logger.info("continuous detection stopped")

    def choose_engine(self):
        path = filedialog.askopenfilename(
            title="选择 Rapfi / Gomocup 引擎程序",
            filetypes=[
                ("可执行文件", "*.exe"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        self.engine_path = path
        self.on_engine_settings_changed()
        logger.info("engine selected path=%s", path)
        self.status_var.set(f"已选择引擎：{Path(path).name}")

    def auto_load_engine(self):
        engine_path = discover_engine_path(Path.cwd())
        if engine_path is None:
            logger.info("auto engine discovery found no engine")
            return
        self.engine_path = str(engine_path)
        self.on_engine_settings_changed()
        logger.info("auto engine loaded path=%s", engine_path)
        self.status_var.set(f"已自动加载引擎：{engine_path.name}")

    def _update_recommendation(self, result):
        if not result.found or result.stones is None:
            return
        if self.recommendation_in_progress:
            self._handle_detection_while_thinking(result)
            return

        own_color = self._own_color()
        if self._try_fast_move_sync(result, own_color, while_thinking=False):
            return

        tracker_update = self._current_board_tracker().observe(
            result.stones,
            own_color,
            self.recommended_move,
            pending_move=self.auto_play_pending_move,
            confidence=getattr(result, "confidence", None),
        )
        self._log_auto_play_sync_tracker("update", result, tracker_update)
        board = tracker_update.board
        change = tracker_update.change
        if not tracker_update.accepted:
            self.thinking_board_change_candidate = None
            self.last_state_detection_result = self._state_detection_result(result, board)
            self.recommendation_source = "等待画面恢复"
            self.recommendation_note = "检测到遮挡，已冻结可信棋盘"
            if tracker_update.relock_requested:
                self.locked_board_detection = None
                self._reset_vision_lock()
                self.recommendation_note = "连续检测到遮挡，正在重新锁定棋盘"
            logger.info(
                "ignored obstructed board observation kind=%s reason=%s relock=%s added=%s removed=%s",
                change.kind,
                tracker_update.reason,
                tracker_update.relock_requested,
                change.diff.added,
                change.diff.removed,
            )
            if tracker_update.reason == "waiting_pending_move":
                self._retry_pending_auto_play(result)
            return

        if tracker_update.reason == "new_game":
            self._reset_recommendation_state_for_new_game()
        self.last_state_detection_result = self._state_detection_result(result, board)
        self.move_history = list(self._current_board_tracker().move_history)
        self._release_auto_play_pending_if_observed(board, own_color)
        if self._resolve_pending_finished_recommendation(board):
            self.previous_board = board.copy()
            return
        self.thinking_board_change_candidate = None
        self._apply_board_change(board, change, own_color, sync_state=False)
        self.previous_board = board.copy()

    def _try_fast_move_sync(self, result, own_color, while_thinking=False):
        fast_event = detect_fast_move_event(
            self.__dict__.get("previous_board"),
            result.stones,
            own_color,
            self.recommended_move,
            confidence=getattr(result, "confidence", None),
        )
        if fast_event is None:
            return False

        tracker_update = self._current_board_tracker().observe(
            fast_event.board,
            own_color,
            self.recommended_move,
            pending_move=self.auto_play_pending_move,
            confidence=getattr(result, "confidence", None),
            skip_stability=True,
        )
        if not tracker_update.accepted:
            logger.info(
                "auto_play_sync fast_move_rejected while_thinking=%s pending_move=%s recommended_move=%s kind=%s reason=%s added=%s removed=%s",
                while_thinking,
                self.__dict__.get("auto_play_pending_move"),
                self.__dict__.get("recommended_move"),
                tracker_update.change.kind,
                tracker_update.reason,
                tracker_update.change.diff.added,
                tracker_update.change.diff.removed,
            )
            logger.info(
                "fast move rejected by tracker while_thinking=%s kind=%s reason=%s added=%s removed=%s",
                while_thinking,
                tracker_update.change.kind,
                tracker_update.reason,
                tracker_update.change.diff.added,
                tracker_update.change.diff.removed,
            )
            return False

        logger.info(
            "fast move accepted while_thinking=%s kind=%s move=%s",
            while_thinking,
            tracker_update.change.kind,
            tracker_update.change.move,
        )
        if while_thinking:
            self._cancel_recommendation()
        self._accept_tracker_update(result, tracker_update, own_color)
        return True

    def _accept_tracker_update(self, result, tracker_update, own_color):
        board = tracker_update.board
        change = tracker_update.change
        if tracker_update.reason == "new_game":
            self._reset_recommendation_state_for_new_game()
        self.last_state_detection_result = self._state_detection_result(result, board)
        self.move_history = list(self._current_board_tracker().move_history)
        self._release_auto_play_pending_if_observed(board, own_color)
        if self._resolve_pending_finished_recommendation(board):
            self.previous_board = board.copy()
            return
        self.thinking_board_change_candidate = None
        self._apply_board_change(board, change, own_color, sync_state=False)
        self.previous_board = board.copy()

    def _resolve_pending_finished_recommendation(self, board):
        held = self.__dict__.get("pending_finished_recommendation")
        snapshot = self.__dict__.get("thinking_board_snapshot")
        if held is None:
            return False
        self.pending_finished_recommendation = None
        self.thinking_visual_untrusted = False
        self.thinking_untrusted_reason = None
        if snapshot is not None and np.array_equal(board, snapshot):
            logger.info("accepted held recommendation after trusted frame request_id=%s", held["request_id"])
            self._accept_finished_recommendation(held)
            return True
        logger.info("discarded held recommendation because trusted board changed request_id=%s", held["request_id"])
        self.thinking_board_snapshot = None
        return False

    def _reset_recommendation_state_for_new_game(self):
        self.pending_recommendation = None
        self.match_time_used_ms = 0
        self.recommended_move = None
        self.recommendation_source = "新一局"
        self.recommendation_note = "检测到新一局，已清空上一局状态"
        self.candidate_moves = []
        self.engine_analysis = None
        self.auto_played_request_id = None
        self.auto_play_pending_move = None
        self.thinking_board_change_candidate = None
        self._clear_thinking_visual_trust_state()

    def _release_auto_play_pending_if_observed(self, board, own_color):
        pending_move = self.__dict__.get("auto_play_pending_move")
        if pending_move is None:
            return
        row, col = pending_move
        if not (0 <= row < board.shape[0] and 0 <= col < board.shape[1]):
            return
        if board[pending_move] == own_color:
            logger.info("auto_play_sync pending_confirmed move=%s own_color=%s", pending_move, own_color)
            logger.info("auto play move confirmed move=%s", pending_move)
            self.auto_play_pending_move = None
        elif board[pending_move] == opponent_color(own_color):
            logger.info("auto_play_sync pending_occupied_by_opponent move=%s own_color=%s", pending_move, own_color)
            logger.info("auto play pending move occupied by opponent move=%s", pending_move)
            self.auto_play_pending_move = None
        else:
            logger.info("auto_play_sync pending_still_waiting move=%s observed=%s own_color=%s", pending_move, int(board[pending_move]), own_color)

    def _retry_pending_auto_play(self, result):
        move = self.__dict__.get("auto_play_pending_move")
        if move is None:
            return
        point = screen_point_for_board_move(result, move, self.__dict__.get("last_capture_scaled_rect"))
        if point is None:
            logger.info("pending auto play retry skipped because screen point is unavailable move=%s", move)
            return
        try:
            self._click_screen_point(point)
        except Exception as exc:
            logger.exception("pending auto play retry failed: %s", exc)
            return
        logger.info("pending auto play retried move=%s point=%s", move, point)
        self._schedule_fast_redetect()

    def _is_obstructed_board_change(self, change):
        if self.previous_board is None:
            return False
        if change.kind == "board_changed_many":
            return True
        if change.kind == "undo_detected":
            return bool(change.diff.added) or len(change.diff.removed) > 2
        if len(change.diff.added) == 1 and not change.diff.removed:
            row, col, stone = change.diff.added[0]
            expected = self._expected_next_color(self.previous_board)
            if expected is not None and stone != expected:
                return True
            return self._is_far_from_existing_stones(row, col)
        return False

    def _is_far_from_existing_stones(self, row, col):
        if self.previous_board is None:
            return False
        occupied = np.argwhere(self.previous_board != 0)
        if occupied.size == 0:
            return False
        distances = np.max(np.abs(occupied - np.array([row, col])), axis=1)
        return bool(np.min(distances) > LEGAL_MOVE_NEIGHBOR_RADIUS)

    def _apply_board_change(self, board, change, own_color, sync_state=True):
        logger.info(
            "board_change kind=%s move=%s added=%s removed=%s own_color=%s",
            change.kind,
            change.move,
            change.diff.added,
            change.diff.removed,
            own_color,
        )
        if self._is_opponent_move_during_own_turn(change, own_color):
            logger.info("ignored impossible opponent move while own turn move=%s", change.move)
            return
        if sync_state:
            self.move_history = update_move_history(self.move_history, change, board)
        logger.info("move_history length=%s tail=%s", len(self.move_history), self.move_history[-8:])

        if change.kind == "initial" and not self._is_own_turn(board, own_color):
            self.recommended_move = None
            self.recommendation_source = "等待对方落子"
            self.recommendation_note = "等待对方落子"
            self.candidate_moves = []
            self.engine_analysis = None
        elif change.kind in {"initial", "normal_opponent_move", "undo_detected", "board_changed_many"}:
            if change.kind == "normal_opponent_move":
                self.recommendation_note = f"对方落子：{format_move(change.move)}"
            elif change.kind == "undo_detected":
                self.recommendation_note = "检测到悔棋，已按当前局面重算"
            elif change.kind == "board_changed_many":
                self.recommendation_note = "棋盘变化较多，已按当前局面重算"
            else:
                self.recommendation_note = "初始局面推荐"
            self._start_recommendation(board, own_color, self.recommendation_note, self.move_history)
        elif change.kind == "own_move_confirmed":
            self._cancel_recommendation()
            self.recommended_move = None
            self.recommendation_source = "等待对方落子"
            self.recommendation_note = f"我方落子已确认：{format_move(change.move)}"
            self.candidate_moves = []
            self.engine_analysis = None
            self.auto_play_pending_move = None
        elif change.kind == "no_change" and self.recommended_move is None and not self.recommendation_in_progress:
            if self._is_own_turn(board, own_color):
                self.recommendation_note = "当前轮到我方，重新开始思考"
                self._start_recommendation(board, own_color, self.recommendation_note, self.move_history)
            else:
                self.recommendation_source = "等待对方落子"

        if sync_state:
            self.previous_board = board
            self._sync_board_tracker_from_app()

    def _handle_detection_while_thinking(self, result):
        self.last_detection_result = result
        own_color = self._own_color()
        thinking_snapshot = self.__dict__.get("thinking_board_snapshot")
        if thinking_snapshot is not None and np.array_equal(result.stones, thinking_snapshot):
            self.thinking_board_change_candidate = None
            self.thinking_visual_untrusted = False
            self.thinking_untrusted_reason = None
            self.last_state_detection_result = self._state_detection_result(result, result.stones)
            logger.info("ignored board observation matching current thinking snapshot")
            return

        if self._try_fast_move_sync(result, own_color, while_thinking=True):
            return

        tracker_update = self._preview_tracker_update(result, own_color)
        self._log_auto_play_sync_tracker("thinking", result, tracker_update)
        board = tracker_update.board
        change = tracker_update.change
        if thinking_snapshot is not None and np.array_equal(board, thinking_snapshot):
            self.thinking_board_change_candidate = None
            self.thinking_visual_untrusted = False
            self.thinking_untrusted_reason = None
            self.last_state_detection_result = self._state_detection_result(result, board)
            logger.info("ignored board observation matching current thinking snapshot")
            return
        if not tracker_update.accepted:
            self.thinking_board_change_candidate = None
            self._mark_thinking_visual_untrusted(tracker_update.reason)
            self.last_state_detection_result = self._state_detection_result(result, board)
            self.recommendation_source = "等待画面恢复"
            self.recommendation_note = "检测到低置信或遮挡，等待棋盘同步"
            if tracker_update.relock_requested:
                self.locked_board_detection = None
                self._reset_vision_lock()
                self.recommendation_note = "连续检测到低置信或遮挡，正在重新锁定棋盘"
            logger.info(
                "ignored untrusted board observation while thinking kind=%s reason=%s relock=%s added=%s removed=%s",
                change.kind,
                tracker_update.reason,
                tracker_update.relock_requested,
                change.diff.added,
                change.diff.removed,
            )
            if tracker_update.reason == "waiting_pending_move":
                self._retry_pending_auto_play(result)
            return

        if not self._is_stable_eligible_thinking_change(change, board, own_color):
            self.thinking_board_change_candidate = None
            logger.info(
                "ignored unstable board observation while thinking kind=%s added=%s removed=%s",
                change.kind,
                change.diff.added,
                change.diff.removed,
            )
            return

        signature = self._thinking_change_signature(board, change)
        candidate_signature, count = self.__dict__.get("thinking_board_change_candidate") or (None, 0)
        count = count + 1 if candidate_signature == signature else 1
        self.thinking_board_change_candidate = (signature, count)
        logger.info(
            "held board change while thinking signature=%s stable_count=%s required=%s",
            signature,
            count,
            STABLE_THINKING_CHANGE_FRAMES,
        )
        if count < STABLE_THINKING_CHANGE_FRAMES:
            return

        tracker_update = self._current_board_tracker().observe(
            result.stones,
            own_color,
            self.recommended_move,
            pending_move=self.auto_play_pending_move,
            confidence=getattr(result, "confidence", None),
            skip_stability=True,
        )
        board = tracker_update.board
        change = tracker_update.change
        if not tracker_update.accepted:
            self.thinking_board_change_candidate = None
            self._mark_thinking_visual_untrusted(tracker_update.reason)
            self.last_state_detection_result = self._state_detection_result(result, board)
            self.recommendation_source = "等待画面恢复"
            self.recommendation_note = "检测到低置信或遮挡，等待棋盘同步"
            logger.info(
                "stable thinking change rejected on commit kind=%s reason=%s added=%s removed=%s",
                change.kind,
                tracker_update.reason,
                change.diff.added,
                change.diff.removed,
            )
            return

        self.thinking_board_change_candidate = None
        self.last_state_detection_result = self._state_detection_result(result, board)
        self.move_history = list(self._current_board_tracker().move_history)
        logger.info("accepted stable board change while thinking kind=%s move=%s", change.kind, change.move)
        self._cancel_recommendation()
        self._release_auto_play_pending_if_observed(board, own_color)
        self._apply_board_change(board, change, own_color, sync_state=False)
        self.previous_board = board.copy()

    def _preview_tracker_update(self, result, own_color):
        tracker = self._current_board_tracker()
        preview_tracker = BoardTracker(
            self.__dict__.get("previous_board"),
            self.__dict__.get("move_history", []),
            relock_after_obstructed=tracker.relock_after_obstructed,
            stable_move_frames=1,
        )
        return preview_tracker.observe(
            result.stones,
            own_color,
            self.recommended_move,
            pending_move=self.auto_play_pending_move,
            confidence=getattr(result, "confidence", None),
            skip_stability=True,
        )

    def _thinking_change_signature(self, board, change):
        occupied = tuple(
            (int(row), int(col), int(board[row, col]))
            for row, col in np.argwhere(board != 0)
        )
        return (
            change.kind,
            tuple(change.diff.added),
            tuple(change.diff.removed),
            occupied,
        )

    def _is_stable_eligible_thinking_change(self, change, board, own_color) -> bool:
        if change.diff.removed:
            return False
        if not change.diff.added:
            return False
        for row, col, stone in change.diff.added:
            if board[row, col] != stone:
                return False
        if self._current_board_tracker().is_legal_catchup_change(change):
            return True
        if change.kind not in {"normal_opponent_move", "own_move_confirmed"}:
            return False
        expected = self._expected_next_color(self.previous_board)
        if len(change.diff.added) == 1:
            row, col, stone = change.diff.added[0]
            if expected is not None and stone != expected:
                return False
            if change.kind == "normal_opponent_move":
                return stone == opponent_color(own_color)
            return stone == own_color
        if change.kind == "normal_opponent_move" and self._is_missed_own_move_then_opponent_reply(change, own_color):
            if expected is not None and expected != own_color:
                return False
            own_move_count = sum(1 for _row, _col, stone in change.diff.added if stone == own_color)
            opponent_move_count = sum(
                1 for _row, _col, stone in change.diff.added if stone == opponent_color(own_color)
            )
            return own_move_count == 1 and opponent_move_count == 1
        return False

    def _expected_next_color(self, board):
        if board is None:
            return BLACK
        black_count = int(np.count_nonzero(board == BLACK))
        white_count = int(np.count_nonzero(board == WHITE))
        return BLACK if black_count == white_count else WHITE

    def _is_opponent_move_during_own_turn(self, change, own_color) -> bool:
        if change.kind != "normal_opponent_move" or self.previous_board is None:
            return False
        if self._is_missed_own_move_then_opponent_reply(change, own_color):
            return False
        return self._is_own_turn(self.previous_board, own_color)

    def _is_missed_own_move_then_opponent_reply(self, change, own_color) -> bool:
        if len(change.diff.added) != 2 or change.diff.removed:
            return False
        added_colors = [stone for _row, _col, stone in change.diff.added]
        return added_colors.count(own_color) == 1 and added_colors.count(opponent_color(own_color)) == 1

    def _start_recommendation(self, board, own_color, note, move_history=None):
        if self.recommendation_in_progress:
            logger.info("recommendation replaced running search note=%s", note)
            self._cancel_recommendation()

        self.thinking_board_change_candidate = None
        self.thinking_visual_untrusted = False
        self.thinking_untrusted_reason = None
        self.pending_finished_recommendation = None
        self.thinking_board_snapshot = board.copy()
        self.recommendation_request_id += 1
        request_id = self.recommendation_request_id
        settings = self._engine_settings()
        engine_path = self.engine_path
        history_snapshot = list(move_history or [])
        self.recommendation_in_progress = True
        self.recommendation_note = f"{note}；正在思考"
        self.recommendation_source = "思考中"
        self.recommended_move = None
        self.candidate_moves = []
        self.engine_analysis = None
        self._start_thinking_progress()
        self.refresh_preview()

        logger.info(
            "recommendation started request_id=%s own_color=%s settings=%s engine_path=%s",
            request_id,
            own_color,
            settings,
            engine_path,
        )
        thread = threading.Thread(
            target=self._recommendation_worker,
            args=(request_id, board.copy(), own_color, engine_path, settings, history_snapshot),
            daemon=True,
        )
        thread.start()

    def _recommendation_worker(self, request_id, board, own_color, engine_path, settings, move_history):
        started_at = time.perf_counter()
        try:
            move, source, status, urgent_moves, engine_move, candidates, analysis = self._compute_recommendation(
                board,
                own_color,
                engine_path,
                settings,
                move_history,
            )
            error = None
        except Exception as exc:
            logger.exception("recommendation worker failed: %s", exc)
            move, source, status, urgent_moves, engine_move, candidates, analysis = (
                None,
                "计算失败",
                "error",
                [],
                None,
                [],
                None,
            )
            error = str(exc)
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        self.recommendation_results.put(
            {
                "request_id": request_id,
                "move": move,
                "source": source,
                "status": status,
                "urgent_moves": urgent_moves,
                "engine_move": engine_move,
                "candidates": candidates,
                "analysis": analysis,
                "elapsed_ms": elapsed_ms,
                "error": error,
            }
        )

    def _close_engine_session(self):
        if self._persistent_engine is not None:
            self._persistent_engine.close()
            self._persistent_engine = None

    def _get_persistent_engine(self, engine_path: str | None) -> PersistentGomocupEngine | None:
        if engine_path is None:
            return None
        if self._persistent_engine is None or self._persistent_engine.executable_path != engine_path:
            self._close_engine_session()
            self._persistent_engine = PersistentGomocupEngine(
                engine_path, timeout_ms=ENGINE_THINK_TIMEOUT_MS
            )
        return self._persistent_engine

    def _two_ply_candidate_result(
        self,
        simulated,
        own_color,
        opponent,
        engine,
        settings,
        candidate,
        simulated_history,
        opponent_analysis,
        deadline,
        log_prefix,
        self_check_timeout_ms,
    ) -> tuple[int | None, int | None]:
        opponent_reply = _analysis_best_move(opponent_analysis)
        if not _is_empty_board_point(simulated, opponent_reply):
            return None, None

        remaining_ms = int((deadline - time.perf_counter()) * 1000)
        if remaining_ms < MIN_POISON_CHECK_TIMEOUT_MS:
            logger.info(
                "%s two_ply skipped candidate=%s opponent_reply=%s remaining_ms=%s",
                log_prefix,
                candidate,
                opponent_reply,
                remaining_ms,
            )
            return None, None

        check_timeout_ms = min(self_check_timeout_ms, remaining_ms)
        reply_board = simulated.copy()
        reply_board[opponent_reply] = opponent
        reply_history = _append_move_history(simulated_history, opponent_reply, opponent)
        own_analysis = engine.analyze(
            reply_board,
            own_color=own_color,
            settings=settings,
            timeout_ms=check_timeout_ms,
            move_history=reply_history,
            time_left_ms=max(check_timeout_ms + 1000, MATCH_BUDGET_MS - self.match_time_used_ms),
        )
        score = _analysis_eval_score(own_analysis)
        if not _analysis_shows_forced_loss(own_analysis):
            return None, score

        distance = _forced_loss_distance(own_analysis)
        logger.info(
            "%s rejected two_ply candidate=%s opponent_reply=%s own_eval=%s",
            log_prefix,
            candidate,
            opponent_reply,
            _latest_eval_text(own_analysis),
        )
        return distance if distance is not None else 0, score

    def _select_non_poisoned_engine_move(
        self,
        board,
        own_color,
        engine,
        settings,
        engine_move,
        candidates,
        move_history,
        deadline,
        max_poison_candidates=MAX_POISON_CHECK_CANDIDATES,
        allow_expanded_poison_check=True,
    ):
        ordered_candidates = _limit_moves(
            _ordered_poison_check_candidates(board, engine_move, candidates),
            max_poison_candidates,
        )
        if not ordered_candidates:
            return engine_move
        anti_blocked_candidates = [
            candidate for candidate in ordered_candidates if _anti_book_blocks_move(move_history, candidate)
        ]
        if anti_blocked_candidates:
            logger.info(
                "anti_book rejected engine candidates=%s",
                sorted(anti_blocked_candidates),
            )
            ordered_candidates = [
                candidate for candidate in ordered_candidates if candidate not in anti_blocked_candidates
            ]
            if not ordered_candidates:
                return None if engine_move in anti_blocked_candidates else engine_move

        opponent = opponent_color(own_color)
        rejected_candidates: set[tuple[int, int]] = set()
        survival_candidates: list[tuple[tuple[int, int], int]] = []
        safe_candidates: list[tuple[tuple[int, int], int | None, int]] = []
        checked_candidates: set[tuple[int, int]] = set()

        for candidate_index, candidate in enumerate(ordered_candidates):
            checked_candidates.add(candidate)
            remaining_ms = int((deadline - time.perf_counter()) * 1000)
            if remaining_ms < MIN_POISON_CHECK_TIMEOUT_MS:
                logger.info("poison_check skipped candidate=%s remaining_ms=%s", candidate, remaining_ms)
                safe_choice = _best_safe_candidate(safe_candidates)
                if safe_choice is not None:
                    return safe_choice[0]
                survival_move = _longest_survival_move(survival_candidates)
                if survival_move is not None:
                    return survival_move
                return None if engine_move in rejected_candidates else engine_move

            check_timeout_ms = min(POISON_CHECK_TIMEOUT_MS, remaining_ms)
            simulated = board.copy()
            simulated[candidate] = own_color
            simulated_history = _append_move_history(move_history, candidate, own_color)
            opponent_analysis = engine.analyze(
                simulated,
                own_color=opponent,
                settings=settings,
                timeout_ms=check_timeout_ms,
                move_history=simulated_history,
                time_left_ms=max(check_timeout_ms + 1000, MATCH_BUDGET_MS - self.match_time_used_ms),
            )
            if _analysis_shows_forced_mate(opponent_analysis):
                logger.info(
                    "poison_check rejected candidate=%s opponent_move=%s opponent_eval=%s",
                    candidate,
                    opponent_analysis.move,
                    _latest_eval_text(opponent_analysis),
                )
                rejected_candidates.add(candidate)
                distance = _forced_mate_distance(opponent_analysis)
                if distance is not None:
                    survival_candidates.append((candidate, distance))
                continue

            distance, score = self._two_ply_candidate_result(
                simulated,
                own_color,
                opponent,
                engine,
                settings,
                candidate,
                simulated_history,
                opponent_analysis,
                deadline,
                "poison_check",
                SELF_CHECK_TIMEOUT_MS,
            )
            if distance is not None:
                rejected_candidates.add(candidate)
                survival_candidates.append((candidate, distance))
                continue

            safe_candidates.append((candidate, score, candidate_index))
            if (
                candidate_index + 1 >= FAST_POISON_CHECK_CANDIDATES
                and (score is None or score >= FAST_POISON_CHECK_MIN_SCORE)
            ):
                safe_choice = _best_safe_candidate(safe_candidates)
                if safe_choice is not None:
                    return safe_choice[0]

        safe_choice = _best_safe_candidate(safe_candidates)
        if safe_choice is not None:
            safe_move, safe_score, _safe_index = safe_choice
            if safe_move != engine_move:
                logger.info(
                    "poison_check replaced engine_move=%s safe_candidate=%s two_ply_score=%s",
                    engine_move,
                    safe_move,
                    safe_score,
                )
            return safe_move

        expanded_candidates = []
        if allow_expanded_poison_check:
            expanded_candidates = [
                candidate
                for candidate in _expanded_poison_check_candidates(board, checked_candidates)
                if not _anti_book_blocks_move(move_history, candidate)
            ]
        if expanded_candidates:
            logger.info(
                "poison_check expanding candidates count=%s rejected=%s",
                len(expanded_candidates),
                sorted(rejected_candidates),
            )

        for candidate in expanded_candidates:
            checked_candidates.add(candidate)
            remaining_ms = int((deadline - time.perf_counter()) * 1000)
            if remaining_ms < MIN_POISON_CHECK_TIMEOUT_MS:
                logger.info("poison_check expansion stopped candidate=%s remaining_ms=%s", candidate, remaining_ms)
                break

            check_timeout_ms = min(POISON_CHECK_TIMEOUT_MS, remaining_ms)
            simulated = board.copy()
            simulated[candidate] = own_color
            simulated_history = _append_move_history(move_history, candidate, own_color)
            opponent_analysis = engine.analyze(
                simulated,
                own_color=opponent,
                settings=settings,
                timeout_ms=check_timeout_ms,
                move_history=simulated_history,
                time_left_ms=max(check_timeout_ms + 1000, MATCH_BUDGET_MS - self.match_time_used_ms),
            )
            if _analysis_shows_forced_mate(opponent_analysis):
                logger.info(
                    "poison_check rejected expanded candidate=%s opponent_move=%s opponent_eval=%s",
                    candidate,
                    opponent_analysis.move,
                    _latest_eval_text(opponent_analysis),
                )
                rejected_candidates.add(candidate)
                distance = _forced_mate_distance(opponent_analysis)
                if distance is not None:
                    survival_candidates.append((candidate, distance))
                continue

            distance, _score = self._two_ply_candidate_result(
                simulated,
                own_color,
                opponent,
                engine,
                settings,
                candidate,
                simulated_history,
                opponent_analysis,
                deadline,
                "poison_check",
                POISON_CHECK_TIMEOUT_MS,
            )
            if distance is not None:
                rejected_candidates.add(candidate)
                survival_candidates.append((candidate, distance))
                continue

            logger.info("poison_check rescued engine_move=%s expanded_candidate=%s", engine_move, candidate)
            return candidate

        survival_choice = _longest_survival_candidate(survival_candidates)
        if survival_choice is not None:
            survival_move, survival_distance = survival_choice
            logger.info(
                "poison_check found no safe candidates; using longest_survival move=%s distance=%s",
                survival_move,
                survival_distance,
            )
            return survival_move

        if engine_move in rejected_candidates:
            logger.info("poison_check found no safe candidates; dropping poisoned engine_move=%s", engine_move)
            return None
        logger.info("poison_check found no safe candidates; keeping unproven engine_move=%s", engine_move)
        return engine_move

    def _move_is_poisoned(
        self,
        board,
        own_color,
        engine,
        settings,
        move,
        move_history,
        deadline,
        log_prefix,
    ):
        remaining_ms = int((deadline - time.perf_counter()) * 1000)
        if remaining_ms < MIN_POISON_CHECK_TIMEOUT_MS:
            logger.info("%s skipped move=%s remaining_ms=%s", log_prefix, move, remaining_ms)
            return False

        check_timeout_ms = min(POISON_CHECK_TIMEOUT_MS, remaining_ms)
        simulated = board.copy()
        simulated[move] = own_color
        opponent_analysis = engine.analyze(
            simulated,
            own_color=opponent_color(own_color),
            settings=settings,
            timeout_ms=check_timeout_ms,
            move_history=_append_move_history(move_history, move, own_color),
            time_left_ms=max(check_timeout_ms + 1000, MATCH_BUDGET_MS - self.match_time_used_ms),
        )
        if not _analysis_shows_forced_mate(opponent_analysis):
            return False

        logger.info(
            "%s rejected move=%s opponent_move=%s opponent_eval=%s",
            log_prefix,
            move,
            opponent_analysis.move,
            _latest_eval_text(opponent_analysis),
        )
        return True

    def _compute_recommendation(self, board, own_color, engine_path, settings, move_history=None):
        think_mode = self._think_mode_config()
        deadline = time.perf_counter() + think_mode.total_budget_ms / 1000
        if own_color == BLACK and not np.any(board):
            center = (board.shape[0] // 2, board.shape[1] // 2)
            return center, "opening_center", "opening_center", [], center, [], None

        if think_mode.poison_style != "none":
            pre_guard = tactical_recommendation(board, engine_move=None, own_color=own_color, deadline=deadline)
            if pre_guard.status != "fallback":
                source = self._recommendation_source_text(pre_guard.status, None)
                return pre_guard.move, source, pre_guard.status, pre_guard.urgent_moves, pre_guard.engine_move, [], None

        if think_mode.poison_style != "none":
            opening_move = _opening_book_move(board, own_color, move_history)
            if opening_move is not None:
                source = self._recommendation_source_text("opening_book", None)
                return opening_move, source, "opening_book", [], opening_move, [], None

        engine_move = None
        engine_source = None
        candidates: list[tuple[int, int]] = []
        analysis = None
        engine = self._get_persistent_engine(engine_path)
        if engine is not None:
            try:
                config_path = apply_engine_settings_to_config_file(engine_path, settings)
                if config_path is not None:
                    logger.info("engine config updated path=%s settings=%s", config_path, settings)
                poison_reserve_ms = max(0, think_mode.total_budget_ms - think_mode.engine_timeout_ms)
                remaining_ms = int((deadline - time.perf_counter()) * 1000) - poison_reserve_ms
                engine_timeout_ms = max(1000, min(think_mode.engine_timeout_ms, remaining_ms))
                time_left_ms = max(engine_timeout_ms + 5000, MATCH_BUDGET_MS - self.match_time_used_ms)
                analysis = engine.analyze(
                    board,
                    own_color=own_color,
                    settings=settings,
                    timeout_ms=engine_timeout_ms,
                    move_history=move_history,
                    time_left_ms=time_left_ms,
                )
                engine_move = analysis.move
                candidates = analysis.candidates
                if think_mode.poison_style not in {"light", "none"}:
                    engine_move = self._select_non_poisoned_engine_move(
                        board,
                        own_color,
                        engine,
                        settings,
                        engine_move,
                        candidates,
                        move_history,
                        deadline,
                        max_poison_candidates=think_mode.max_poison_candidates,
                        allow_expanded_poison_check=think_mode.allow_expanded_poison_check,
                    )
                if engine_move is not None:
                    engine_source = f"引擎：{Path(engine_path).name}"
            except RuntimeError as exc:
                logger.exception("engine recommendation failed: %s", exc)

        if think_mode.poison_style in {"light", "none"} and _is_empty_board_point(board, engine_move):
            recommendation = TacticalRecommendation(
                move=engine_move,
                status="engine",
                urgent_moves=[],
                engine_move=engine_move,
            )
        else:
            recommendation = tactical_recommendation(board, engine_move=engine_move, own_color=own_color, deadline=deadline)
        final_move = recommendation.move
        if _anti_book_blocks_move(move_history, final_move):
            logger.info("anti_book rejected final_move=%s", final_move)
            if (
                engine_move is not None
                and engine_move != final_move
                and _is_empty_board_point(board, engine_move)
                and not _anti_book_blocks_move(move_history, engine_move)
            ):
                final_move = engine_move
            else:
                final_move = None
        if (
            think_mode.poison_style not in {"light", "none"}
            and
            engine is not None
            and engine_move is not None
            and final_move is not None
            and final_move != engine_move
            and self._move_is_poisoned(
                board,
                own_color,
                engine,
                settings,
                final_move,
                move_history,
                deadline,
                "final_poison_check",
            )
        ):
            logger.info("final_poison_check reverted final_move=%s to engine_move=%s", final_move, engine_move)
            final_move = engine_move
        source = self._recommendation_source_text(recommendation.status, engine_source)
        return (
            final_move,
            source,
            recommendation.status,
            recommendation.urgent_moves,
            recommendation.engine_move,
            candidates,
            analysis,
        )

    def _poll_recommendation_results(self):
        while True:
            try:
                result = self.recommendation_results.get_nowait()
            except queue.Empty:
                break
            self._finish_recommendation(result)
        self.after(100, self._poll_recommendation_results)

    def _accept_finished_recommendation(self, result):
        self.recommended_move = result["move"]
        self.recommendation_source = result["source"]
        self.candidate_moves = result.get("candidates", [])
        self.engine_analysis = result.get("analysis")
        if result["error"]:
            self.recommendation_note = f"思考失败：{result['error']}"
        else:
            self.recommendation_note = f"思考完成，用时 {result['elapsed_ms'] / 1000:.1f}s"
        logger.info(
            "tactical_guard status=%s urgent_moves=%s engine_move=%s final_move=%s source=%s elapsed_ms=%.2f",
            result["status"],
            result["urgent_moves"],
            result["engine_move"],
            result["move"],
            result["source"],
            result["elapsed_ms"],
        )
        logger.info(
            "recommendation move=%s text=%s source=%s",
            self.recommended_move,
            format_move(self.recommended_move),
            self.recommendation_source,
        )
        analysis_summary = format_analysis_summary(self.engine_analysis)
        self.status_var.set(
            f"思考完成\n推荐落点：{format_move(self.recommended_move)}\n"
            f"推荐来源：{self.recommendation_source}\n用时：{result['elapsed_ms'] / 1000:.1f}s"
            + (f"\n{analysis_summary}" if analysis_summary else "")
        )
        self._maybe_auto_play_recommendation(result)
        if self.image_bgr is not None and self.last_detection_result is not None:
            self.result_image_bgr = self._build_result_preview(self.last_detection_result)
        self.refresh_preview()

    def _finish_recommendation(self, result):
        if result["request_id"] != self.recommendation_request_id:
            logger.info("stale recommendation ignored request_id=%s", result["request_id"])
            return

        if self.__dict__.get("thinking_visual_untrusted"):
            logger.info(
                "auto_play_sync recommendation_held request_id=%s reason=%s pending_move=%s board_candidate=%s",
                result["request_id"],
                self.__dict__.get("thinking_untrusted_reason"),
                self.__dict__.get("auto_play_pending_move"),
                self.__dict__.get("thinking_board_change_candidate"),
            )
            logger.info(
                "recommendation result held until trusted frame request_id=%s reason=%s",
                result["request_id"],
                self.__dict__.get("thinking_untrusted_reason"),
            )
            self.pending_recommendation = None
            self.pending_finished_recommendation = result
            self.recommendation_in_progress = False
            self._stop_thinking_progress(result["elapsed_ms"], label="思考：等待画面恢复确认")
            self.recommended_move = None
            self.recommendation_source = "等待画面恢复"
            self.recommendation_note = "思考完成，等待可信棋盘帧确认后再使用结果"
            self.candidate_moves = []
            self.engine_analysis = None
            self.status_var.set("思考完成，等待画面恢复确认")
            self.refresh_preview()
            return

        if self.__dict__.get("thinking_board_change_candidate") is not None:
            logger.info(
                "auto_play_sync recommendation_waiting_board_sync request_id=%s pending_move=%s board_candidate=%s",
                result["request_id"],
                self.__dict__.get("auto_play_pending_move"),
                self.__dict__.get("thinking_board_change_candidate"),
            )
            logger.info(
                "recommendation result ignored while board sync is pending request_id=%s",
                result["request_id"],
            )
            self.pending_recommendation = None
            self.thinking_board_change_candidate = None
            self.recommendation_in_progress = False
            self._stop_thinking_progress(result["elapsed_ms"], label="思考：等待棋盘同步")
            self.recommended_move = None
            self.recommendation_source = "等待棋盘同步"
            self.recommendation_note = "检测到棋盘变化，等待连续确认后重新思考"
            self.candidate_moves = []
            self.engine_analysis = None
            self.refresh_preview()
            return

        self.recommendation_in_progress = False
        self._stop_thinking_progress(result["elapsed_ms"])
        self.match_time_used_ms += int(result["elapsed_ms"])

        if self.pending_recommendation is not None:
            board, own_color, note, move_history = self.pending_recommendation
            self.pending_recommendation = None
            logger.info("starting queued recommendation after request_id=%s", result["request_id"])
            self._start_recommendation(board, own_color, note, move_history)
            return

        self._accept_finished_recommendation(result)

    def _maybe_auto_play_recommendation(self, result):
        if not self.auto_play_enabled_var.get():
            return
        request_id = result.get("request_id")
        if request_id == self.auto_played_request_id:
            return
        if self.auto_play_pending_move is not None:
            logger.info("auto play skipped while waiting for move confirmation move=%s", self.auto_play_pending_move)
            return
        move = result.get("move")
        if move is None:
            return
        detection_result = self.__dict__.get("last_state_detection_result") or self.last_detection_result
        board = getattr(detection_result, "stones", None)
        if board is not None:
            if not self._is_own_turn(board, self._own_color()):
                logger.info("auto play skipped because it is not own turn")
                return
            row, col = move
            if not (0 <= row < board.shape[0] and 0 <= col < board.shape[1]) or board[row, col] != 0:
                logger.info("auto play skipped because move is occupied move=%s", move)
                return
        if self.continuous_after_id is None:
            logger.info("auto play skipped because continuous detection is not running")
            return

        point = screen_point_for_board_move(detection_result, move, self.last_capture_scaled_rect)
        if point is None:
            logger.info("auto play skipped because screen point is unavailable move=%s", move)
            return

        try:
            self._click_screen_point(point)
        except Exception as exc:
            logger.exception("auto play click failed: %s", exc)
            self.status_var.set(f"{self.status_var.get()}\n自动落子失败：{exc}")
            return

        self.auto_played_request_id = request_id
        self.auto_play_pending_move = move
        logger.info("auto_play_sync clicked request_id=%s move=%s point=%s pending_move=%s", request_id, move, point, self.auto_play_pending_move)
        logger.info("auto play clicked request_id=%s move=%s point=%s", request_id, move, point)
        self.status_var.set(f"{self.status_var.get()}\n自动落子：已点击 {point[0]}, {point[1]}")
        # 落子后快速轮询，及时捕捉对方落子，避免 800ms 固定间隔漏帧
        self._schedule_fast_redetect()

    def _is_own_turn(self, board, own_color):
        black_count = int(np.count_nonzero(board == BLACK))
        white_count = int(np.count_nonzero(board == WHITE))
        if own_color == BLACK:
            return black_count == white_count
        return black_count == white_count + 1

    def _click_screen_point(self, point):
        click_mode = _click_mode_key(self.click_mode_var.get())
        double_click = click_mode in {"double", "hover_then_double_click"}
        hover_then_click = click_mode in {"hover_then_click", "hover_then_double_click"}
        logger.info(
            "auto click mode=%s point=%s double_click=%s hover_then_click=%s",
            click_mode,
            point,
            double_click,
            hover_then_click,
        )
        if not click_screen_point(point, double_click=double_click, hover_then_click=hover_then_click):
            raise RuntimeError("当前系统不支持屏幕点击")

    def _schedule_fast_redetect(self, delays_ms=(150, 300, 500, 800)):
        """落子后以短间隔轮询，直到确认对方落子，然后恢复正常节奏。"""
        def _try(remaining):
            if not remaining:
                return
            if self.tracked_region_rect is None or self.continuous_after_id is None:
                return
            # 如果 pending_move 已清零说明已确认，正常循环会接管
            if self.auto_play_pending_move is None:
                return
            if self.capture_tracked_region():
                self._detect_loaded_image(show_busy=False)
            next_delays = remaining[1:]
            if next_delays:
                self.after(next_delays[0], lambda: _try(next_delays))

        if delays_ms:
            self.after(delays_ms[0], lambda: _try(delays_ms[1:]))

    def _cancel_recommendation(self):
        self.pending_recommendation = None
        self.thinking_board_change_candidate = None
        self._clear_thinking_visual_trust_state()
        self._close_engine_session()
        if self.recommendation_in_progress:
            self.recommendation_request_id += 1
            self.recommendation_in_progress = False
            self._stop_thinking_progress(0, label="思考：已取消")

    def _start_thinking_progress(self):
        think_mode = self._think_mode_config()
        self.thinking_started_at = time.perf_counter()
        self.thinking_progress_var.set(0)
        self.thinking_status_var.set(
            f"思考中：{think_mode.label}，0.0s / {think_mode.total_budget_ms / 1000:.1f}s"
        )
        if self.thinking_after_id is not None:
            self.after_cancel(self.thinking_after_id)
            self.thinking_after_id = None
        self._update_thinking_progress()

    def _update_thinking_progress(self):
        if not self.recommendation_in_progress or self.thinking_started_at is None:
            self.thinking_after_id = None
            return

        think_mode = self._think_mode_config()
        elapsed_ms = (time.perf_counter() - self.thinking_started_at) * 1000
        progress_ms = min(elapsed_ms, think_mode.total_budget_ms)
        self.thinking_progress_var.set(progress_ms)
        elapsed_seconds = elapsed_ms / 1000
        total_seconds = think_mode.total_budget_ms / 1000
        if elapsed_ms >= think_mode.total_budget_ms:
            self.thinking_status_var.set(
                f"思考中：{think_mode.label}，{elapsed_seconds:.1f}s / {total_seconds:.1f}s，等待收尾"
            )
        else:
            self.thinking_status_var.set(
                f"思考中：{think_mode.label}，{elapsed_seconds:.1f}s / {total_seconds:.1f}s"
            )
        self.thinking_after_id = self.after(100, self._update_thinking_progress)

    def _stop_thinking_progress(self, elapsed_ms, label=None):
        if self.thinking_after_id is not None:
            self.after_cancel(self.thinking_after_id)
            self.thinking_after_id = None
        self.thinking_started_at = None
        total_budget_ms = self._think_mode_config().total_budget_ms
        self.thinking_progress_var.set(min(max(elapsed_ms, 0), total_budget_ms))
        if label is not None:
            self.thinking_status_var.set(label)
        else:
            self.thinking_status_var.set(f"思考完成：{elapsed_ms / 1000:.1f}s")

    def _think_mode_config(self) -> ThinkModeConfig:
        var = self.__dict__.get("think_mode_var")
        raw_value = var.get() if var is not None else DEFAULT_THINK_MODE
        key = THINK_MODE_KEYS_BY_LABEL.get(raw_value, raw_value)
        return THINK_MODE_CONFIGS.get(key, THINK_MODE_CONFIGS[DEFAULT_THINK_MODE])

    def _engine_settings(self):
        try:
            thread_num = int(self.thread_count_var.get())
        except (TypeError, ValueError):
            thread_num = 1
        try:
            hash_mb = int(self.hash_mb_var.get())
        except (TypeError, ValueError):
            hash_mb = 128
        candidate_label = self.candidate_range_var.get()
        return EngineSettings(
            thread_num=max(1, thread_num),
            hash_mb=max(1, hash_mb),
            candidate_range=CANDIDATE_RANGES.get(candidate_label, "square3_line4"),
        )

    def on_engine_settings_changed(self):
        settings = self._engine_settings()
        logger.info("engine settings changed settings=%s", settings)
        self._close_engine_session()
        if self.engine_path:
            try:
                config_path = apply_engine_settings_to_config_file(self.engine_path, settings)
                if config_path is not None:
                    logger.info("engine config updated path=%s settings=%s", config_path, settings)
            except Exception as exc:
                logger.exception("engine settings update failed: %s", exc)
                self.status_var.set(f"引擎设置写入失败：{exc}")

    def on_auto_play_changed(self):
        self.auto_played_request_id = None
        if not self.auto_play_enabled_var.get():
            self.auto_play_pending_move = None
        enabled = self.auto_play_enabled_var.get()
        logger.info("auto play changed enabled=%s", enabled)
        if enabled:
            self.status_var.set("自动落子已开启")
            if self.recommended_move is not None and not self.recommendation_in_progress:
                self._maybe_auto_play_recommendation(
                    {"request_id": self.recommendation_request_id, "move": self.recommended_move}
                )
        else:
            self.status_var.set("自动落子已关闭")

    def _recommendation_source_text(self, status, engine_source):
        if status == "win_now":
            return "本地战术：一手取胜"
        if status == "forced_defense":
            return "本地战术：强制防守"
        if status == "cannot_defend_all":
            return "本地战术：危险，无法一手全防"
        if status == "threat_guard":
            return "本地战术：连续威胁防守"
        if status == "opening_book":
            return "opening book"
        if status == "engine" and engine_source is not None:
            return engine_source
        return "内置保底"

    def on_color_changed(self):
        self._cancel_recommendation()
        self.previous_board = None
        self.move_history = []
        self.match_time_used_ms = 0
        self.recommended_move = None
        self.recommendation_source = "无"
        self.recommendation_note = "切换我方颜色后等待重新检测"
        self.candidate_moves = []
        self.engine_analysis = None
        self.last_state_detection_result = None
        self.locked_board_detection = None
        self._reset_board_tracker()
        self.auto_played_request_id = None
        self.auto_play_pending_move = None
        self.thinking_board_change_candidate = None
        self._clear_thinking_visual_trust_state()
        logger.info("own color changed own_color=%s", self._own_color())
        self.status_var.set(f"已切换我方：{self._own_color_text()}")

    def _on_rethink_clicked(self):
        board = self.__dict__.get("previous_board")
        if board is None:
            self.status_var.set("未检测到棋盘，请先打开图片或框选区域")
            return
        own_color = self._own_color()
        if not self._is_own_turn(board, own_color):
            self.status_var.set("当前不是己方回合，无需思考")
            self.recommendation_note = "等待对方落子"
            self.recommendation_source = "等待对方落子"
            self.recommended_move = None
            self._cancel_recommendation()
            return
        self._cancel_recommendation()
        note = "用户手动触发重新思考"
        self.recommendation_note = note
        self._start_recommendation(board, own_color, note, self.move_history)
        self.status_var.set("已触发重新思考")

    def _own_color(self):
        return BLACK if self.own_color_var.get() == "black" else WHITE

    def _own_color_text(self):
        return "黑棋（先手）" if self._own_color() == BLACK else "白棋（后手）"

    def _open_settings_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title("设置")
        dlg.transient(self)
        dlg.grab_set()
        dlg.resizable(False, False)

        frame = ttk.Frame(dlg, padding=16)
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="我方颜色").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(
            frame,
            textvariable=self.own_color_var,
            values=("white", "black"),
            state="readonly",
            width=14,
        ).grid(row=0, column=1, sticky="ew", pady=4, padx=(8, 0))

        ttk.Label(frame, text="线程数").grid(row=1, column=0, sticky="w", pady=4)
        thread_spin = ttk.Spinbox(
            frame,
            from_=1,
            to=max(1, (os.cpu_count() or 1) * 2),
            textvariable=self.thread_count_var,
            width=14,
            command=self.on_engine_settings_changed,
        )
        thread_spin.grid(row=1, column=1, sticky="ew", pady=4, padx=(8, 0))
        thread_spin.bind("<FocusOut>", lambda _event: self.on_engine_settings_changed())

        ttk.Label(frame, text="置换表 (MB)").grid(row=2, column=0, sticky="w", pady=4)
        hash_box = ttk.Combobox(
            frame,
            textvariable=self.hash_mb_var,
            values=("32", "64", "128", "256", "512"),
            state="readonly",
            width=14,
        )
        hash_box.grid(row=2, column=1, sticky="ew", pady=4, padx=(8, 0))
        hash_box.bind("<<ComboboxSelected>>", lambda _event: self.on_engine_settings_changed())

        ttk.Label(frame, text="选点范围").grid(row=3, column=0, sticky="w", pady=4)
        range_box = ttk.Combobox(
            frame,
            textvariable=self.candidate_range_var,
            values=tuple(CANDIDATE_RANGES.keys()),
            state="readonly",
            width=14,
        )
        range_box.grid(row=3, column=1, sticky="ew", pady=4, padx=(8, 0))
        range_box.bind("<<ComboboxSelected>>", lambda _event: self.on_engine_settings_changed())

        ttk.Label(frame, text="落子方式").grid(row=4, column=0, sticky="w", pady=4)
        click_mode_box = ttk.Combobox(
            frame,
            textvariable=self.click_mode_display_var,
            values=CLICK_MODE_DISPLAY_VALUES,
            state="readonly",
            width=24,
        )
        click_mode_box.grid(row=4, column=1, sticky="ew", pady=4, padx=(8, 0))
        click_mode_box.bind(
            "<<ComboboxSelected>>",
            lambda _event: self.click_mode_var.set(_click_mode_key(self.click_mode_display_var.get())),
        )

        ttk.Label(frame, text="思考模式").grid(row=5, column=0, sticky="w", pady=4)
        think_mode_box = ttk.Combobox(
            frame,
            textvariable=self.think_mode_display_var,
            values=THINK_MODE_DISPLAY_VALUES,
            state="readonly",
            width=24,
        )
        think_mode_box.grid(row=5, column=1, sticky="ew", pady=4, padx=(8, 0))
        think_mode_box.bind(
            "<<ComboboxSelected>>",
            lambda _event: self.think_mode_var.set(
                THINK_MODE_KEYS_BY_LABEL.get(self.think_mode_display_var.get(), DEFAULT_THINK_MODE)
            ),
        )

        ttk.Checkbutton(
            frame,
            text="显示检测叠加结果",
            variable=self.show_result,
            command=self.refresh_preview,
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 4))

        ttk.Checkbutton(
            frame,
            text="自动落子（需先框选）",
            variable=self.auto_play_enabled_var,
            command=self.on_auto_play_changed,
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=4)

        ttk.Button(frame, text="关闭", command=dlg.destroy).grid(
            row=8, column=0, columnspan=2, pady=(12, 0)
        )

        # Center the dialog over the main window
        self.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() // 2) - (dlg.winfo_reqwidth() // 2)
        y = self.winfo_y() + (self.winfo_height() // 2) - (dlg.winfo_reqheight() // 2)
        dlg.geometry(f"+{x}+{y}")

    def _set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.open_button.configure(state=state)
        self.select_button.configure(state=state)
        self.detect_button.configure(state=state)
        self.engine_button.configure(state=state)
        self.configure(cursor="watch" if busy else "")

    def on_close(self):
        self.stop_continuous_detection()
        self._close_engine_session()
        self.destroy()

    def refresh_preview(self):
        image = self._current_preview_image()
        if image is None:
            self.preview_label.configure(text="打开图片后将在这里预览", image="")
            return

        label_width = max(self.preview_label.winfo_width(), 1)
        label_height = max(self.preview_label.winfo_height(), 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        pil_image.thumbnail((label_width, label_height), Image.Resampling.LANCZOS)
        self.preview_ref = ImageTk.PhotoImage(pil_image)
        self.preview_label.configure(image=self.preview_ref, text="")

    def _current_preview_image(self):
        if self.show_result.get() and self.result_image_bgr is not None:
            return self.result_image_bgr
        return self.image_bgr


if __name__ == "__main__":
    enable_windows_dpi_awareness()
    log_file = configure_logging()
    logger.info("application started log_file=%s", log_file)
    app = WuziqiDetectorApp()
    app.mainloop()
