from __future__ import annotations

import ctypes
import logging
import os
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

INPUT_MOUSE = 0
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
MK_LBUTTON = 0x0001
HOVER_THEN_CLICK_DELAY_SECONDS = 0.45
MOUSE_CLICK_HOLD_SECONDS = 0.06
CURSOR_POSITION_TOLERANCE_PIXELS = 2
CLICK_POSITION_TOLERANCE_PIXELS = 24
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
GA_ROOT = 2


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


@dataclass(frozen=True)
class CursorMoveProbeResult:
    supported: bool
    moved: bool
    reason: str
    start: tuple[int, int] | None = None
    target: tuple[int, int] | None = None
    after_set_cursor: tuple[int, int] | None = None
    after_absolute_move: tuple[int, int] | None = None
    restored: tuple[int, int] | None = None
    set_cursor_succeeded: bool | None = None
    set_cursor_last_error: int | None = None
    absolute_move_sent: bool | None = None


def _user32():
    windll = getattr(ctypes, "windll", None)
    windll_user32 = getattr(windll, "user32", None) if windll is not None else None
    if windll_user32 is not None and windll_user32.__class__.__module__ != "ctypes":
        return windll_user32
    if hasattr(ctypes, "WinDLL"):
        try:
            return ctypes.WinDLL("user32", use_last_error=True)
        except Exception as exc:
            logger.debug("load user32 with last_error failed: %s", exc)
    return windll_user32


def _clear_last_windows_error():
    set_last_error = getattr(ctypes, "set_last_error", None)
    if not callable(set_last_error):
        return
    try:
        set_last_error(0)
    except Exception:
        pass


def _last_windows_error():
    get_last_error = getattr(ctypes, "get_last_error", None)
    if not callable(get_last_error):
        return None
    try:
        return int(get_last_error())
    except Exception:
        return None


def _activate_window_at_point(user32, x, y):
    if not hasattr(user32, "WindowFromPoint") or not hasattr(user32, "SetForegroundWindow"):
        return False
    try:
        hwnd = user32.WindowFromPoint(POINT(int(x), int(y)))
        if not hwnd:
            return False
        root_hwnd = _root_window(user32, hwnd)
        logger.info(
            "activate target window hwnd=%s root_hwnd=%s class=%s root_class=%s title=%s root_title=%s",
            hwnd,
            root_hwnd,
            _window_class_name(user32, hwnd),
            _window_class_name(user32, root_hwnd),
            _window_text(user32, hwnd),
            _window_text(user32, root_hwnd),
        )
        return bool(user32.SetForegroundWindow(root_hwnd))
    except Exception as exc:
        logger.debug("activate target window failed: %s", exc)
        return False


def _root_window(user32, hwnd):
    if not hwnd or not hasattr(user32, "GetAncestor"):
        return hwnd
    try:
        root_hwnd = user32.GetAncestor(hwnd, GA_ROOT)
        return root_hwnd or hwnd
    except Exception as exc:
        logger.debug("GetAncestor failed hwnd=%s error=%s", hwnd, exc)
        return hwnd


def _window_text(user32, hwnd):
    if not hasattr(user32, "GetWindowTextLengthW") or not hasattr(user32, "GetWindowTextW"):
        return ""
    try:
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return ""
        buffer = ctypes.create_unicode_buffer(length + 1)
        copied = user32.GetWindowTextW(hwnd, buffer, length + 1)
        if copied <= 0:
            return ""
        return buffer.value
    except Exception as exc:
        logger.debug("GetWindowTextW failed hwnd=%s error=%s", hwnd, exc)
        return ""


def _window_class_name(user32, hwnd):
    if not hasattr(user32, "GetClassNameW"):
        return ""
    try:
        buffer = ctypes.create_unicode_buffer(256)
        copied = user32.GetClassNameW(hwnd, buffer, len(buffer))
        if copied <= 0:
            return ""
        return buffer.value
    except Exception as exc:
        logger.debug("GetClassNameW failed hwnd=%s error=%s", hwnd, exc)
        return ""


def _mouse_lparam(x, y):
    return (int(y) & 0xFFFF) << 16 | (int(x) & 0xFFFF)


def click_screen_point_via_window_message(point):
    if point is None:
        return False
    x, y = point
    if os.name != "nt":
        return False
    user32 = _user32()
    if user32 is None:
        return False
    if not hasattr(user32, "WindowFromPoint") or not hasattr(user32, "ScreenToClient") or not hasattr(user32, "PostMessageW"):
        return False

    screen_point = POINT(int(x), int(y))
    try:
        hwnd = user32.WindowFromPoint(screen_point)
    except Exception as exc:
        logger.info("window-message click failed finding hwnd point=%s error=%s", point, exc)
        return False
    if not hwnd:
        logger.info("window-message click found no hwnd point=%s", point)
        return False

    client_point = POINT(int(x), int(y))
    try:
        if not user32.ScreenToClient(hwnd, ctypes.byref(client_point)):
            logger.info("window-message click ScreenToClient failed hwnd=%s point=%s", hwnd, point)
            return False
    except Exception as exc:
        logger.info("window-message click ScreenToClient error hwnd=%s point=%s error=%s", hwnd, point, exc)
        return False

    client_x, client_y = int(client_point.x), int(client_point.y)
    lparam = _mouse_lparam(client_x, client_y)
    title = _window_text(user32, hwnd)
    class_name = _window_class_name(user32, hwnd)
    logger.info(
        "window-message click hwnd=%s class=%s title=%s screen=%s client=(%s, %s)",
        hwnd,
        class_name,
        title,
        point,
        client_x,
        client_y,
    )
    messages = (
        (WM_MOUSEMOVE, 0),
        (WM_LBUTTONDOWN, MK_LBUTTON),
        (WM_LBUTTONUP, 0),
    )
    for message, wparam in messages:
        try:
            _clear_last_windows_error()
            if not user32.PostMessageW(hwnd, message, wparam, lparam):
                last_error = _last_windows_error()
                logger.info(
                    "window-message click PostMessageW failed hwnd=%s message=%s wparam=%s lparam=%s last_error=%s",
                    hwnd,
                    message,
                    wparam,
                    lparam,
                    last_error,
                )
                return False
        except Exception as exc:
            logger.info(
                "window-message click PostMessageW error hwnd=%s message=%s error=%s",
                hwnd,
                message,
                exc,
            )
            return False
        if message == WM_LBUTTONDOWN:
            time.sleep(MOUSE_CLICK_HOLD_SECONDS)
    return True


def _send_mouse_button_event(user32, flag):
    if hasattr(user32, "SendInput"):
        try:
            input_event = INPUT()
            input_event.type = INPUT_MOUSE
            input_event.mi = MOUSEINPUT(0, 0, 0, flag, 0, None)
            _clear_last_windows_error()
            sent = user32.SendInput(1, ctypes.byref(input_event), ctypes.sizeof(INPUT))
            if sent == 1:
                return True
            logger.info("SendInput returned %s flag=%s last_error=%s", sent, flag, _last_windows_error())
        except Exception as exc:
            logger.info("SendInput failed flag=%s last_error=%s error=%s", flag, _last_windows_error(), exc)

    if not hasattr(user32, "mouse_event"):
        return False
    user32.mouse_event(flag, 0, 0, 0, 0)
    return True


def _current_cursor_position(user32):
    if not hasattr(user32, "GetCursorPos"):
        return None
    point = POINT()
    try:
        if not user32.GetCursorPos(ctypes.byref(point)):
            return None
    except Exception as exc:
        logger.debug("GetCursorPos failed: %s", exc)
        return None
    return int(point.x), int(point.y)


def _cursor_is_at_point(user32, x, y, tolerance=CURSOR_POSITION_TOLERANCE_PIXELS):
    current = _current_cursor_position(user32)
    if current is None:
        return True
    return abs(current[0] - int(x)) <= tolerance and abs(current[1] - int(y)) <= tolerance


def _virtual_screen_rect(user32):
    if not hasattr(user32, "GetSystemMetrics"):
        return 0, 0, 65535, 65535
    try:
        left = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        top = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        width = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        height = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    except Exception as exc:
        logger.debug("GetSystemMetrics virtual screen failed: %s", exc)
        return 0, 0, 65535, 65535
    return left, top, max(1, width), max(1, height)


def _absolute_mouse_coordinate(value, origin, size):
    if size <= 1:
        return 0
    relative = (float(value) - float(origin)) * 65535.0 / float(size - 1)
    return int(round(max(0.0, min(65535.0, relative))))


def _absolute_mouse_coordinates(user32, x, y):
    left, top, width, height = _virtual_screen_rect(user32)
    dx = _absolute_mouse_coordinate(x, left, width)
    dy = _absolute_mouse_coordinate(y, top, height)
    return dx, dy


def _clamp_screen_point(user32, x, y):
    left, top, width, height = _virtual_screen_rect(user32)
    clamped_x = max(left, min(left + width - 1, int(x)))
    clamped_y = max(top, min(top + height - 1, int(y)))
    return clamped_x, clamped_y


def _send_absolute_mouse_move(user32, x, y):
    dx, dy = _absolute_mouse_coordinates(user32, x, y)
    if not hasattr(user32, "SendInput"):
        return _send_absolute_mouse_event_move(user32, dx, dy)
    input_event = INPUT()
    input_event.type = INPUT_MOUSE
    input_event.mi = MOUSEINPUT(
        dx,
        dy,
        0,
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        0,
        None,
    )
    try:
        _clear_last_windows_error()
        sent = user32.SendInput(1, ctypes.byref(input_event), ctypes.sizeof(INPUT))
        if sent == 1:
            return True
        logger.info(
            "absolute SendInput move returned %s dx=%s dy=%s last_error=%s",
            sent,
            dx,
            dy,
            _last_windows_error(),
        )
        return False
    except Exception as exc:
        logger.info("absolute SendInput move failed last_error=%s error=%s", _last_windows_error(), exc)
        return _send_absolute_mouse_event_move(user32, dx, dy)


def _send_absolute_mouse_event_move(user32, dx, dy):
    if not hasattr(user32, "mouse_event"):
        return False
    user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, int(dx), int(dy), 0, 0)
    return True


def probe_cursor_move(offset=(80, 0), settle_seconds=0.08):
    if os.name != "nt":
        return CursorMoveProbeResult(supported=False, moved=False, reason="not_windows")
    user32 = _user32()
    if user32 is None:
        return CursorMoveProbeResult(supported=False, moved=False, reason="user32_unavailable")
    if not hasattr(user32, "SetCursorPos"):
        return CursorMoveProbeResult(supported=False, moved=False, reason="SetCursorPos_unavailable")

    start = _current_cursor_position(user32)
    if start is None:
        return CursorMoveProbeResult(supported=False, moved=False, reason="GetCursorPos_failed")

    target = _clamp_screen_point(user32, start[0] + int(offset[0]), start[1] + int(offset[1]))
    _clear_last_windows_error()
    try:
        set_cursor_succeeded = bool(user32.SetCursorPos(target[0], target[1]))
        set_cursor_last_error = None if set_cursor_succeeded else _last_windows_error()
    except Exception as exc:
        set_cursor_succeeded = False
        set_cursor_last_error = _last_windows_error()
        logger.info("input probe SetCursorPos error target=%s last_error=%s error=%s", target, set_cursor_last_error, exc)

    if settle_seconds > 0:
        time.sleep(settle_seconds)
    after_set_cursor = _current_cursor_position(user32)
    moved = after_set_cursor is not None and abs(after_set_cursor[0] - target[0]) <= CURSOR_POSITION_TOLERANCE_PIXELS and abs(after_set_cursor[1] - target[1]) <= CURSOR_POSITION_TOLERANCE_PIXELS

    absolute_move_sent = None
    after_absolute_move = None
    if not moved:
        absolute_move_sent = _send_absolute_mouse_move(user32, target[0], target[1])
        if settle_seconds > 0:
            time.sleep(settle_seconds)
        after_absolute_move = _current_cursor_position(user32)
        moved = after_absolute_move is not None and abs(after_absolute_move[0] - target[0]) <= CURSOR_POSITION_TOLERANCE_PIXELS and abs(after_absolute_move[1] - target[1]) <= CURSOR_POSITION_TOLERANCE_PIXELS

    try:
        user32.SetCursorPos(start[0], start[1])
        if settle_seconds > 0:
            time.sleep(settle_seconds)
    except Exception as exc:
        logger.info("input probe restore cursor failed start=%s error=%s", start, exc)
    restored = _current_cursor_position(user32)

    result = CursorMoveProbeResult(
        supported=True,
        moved=bool(moved),
        reason="moved" if moved else "cursor_did_not_reach_target",
        start=start,
        target=target,
        after_set_cursor=after_set_cursor,
        after_absolute_move=after_absolute_move,
        restored=restored,
        set_cursor_succeeded=set_cursor_succeeded,
        set_cursor_last_error=set_cursor_last_error,
        absolute_move_sent=absolute_move_sent,
    )
    logger.info("input probe result=%s", result)
    return result


def _move_cursor_to_point(user32, x, y):
    if not hasattr(user32, "SetCursorPos"):
        logger.info("SetCursorPos unavailable target=(%s, %s)", int(x), int(y))
        return False
    set_cursor_succeeded = False
    set_cursor_last_error = None
    try:
        _clear_last_windows_error()
        set_cursor_succeeded = bool(user32.SetCursorPos(int(x), int(y)))
        if not set_cursor_succeeded:
            set_cursor_last_error = _last_windows_error()
    except Exception as exc:
        set_cursor_last_error = _last_windows_error()
        logger.info(
            "SetCursorPos error target=(%s, %s) last_error=%s error=%s",
            int(x),
            int(y),
            set_cursor_last_error,
            exc,
        )
    if _cursor_is_at_point(user32, x, y, tolerance=CLICK_POSITION_TOLERANCE_PIXELS):
        return True
    if not set_cursor_succeeded:
        logger.info(
            "SetCursorPos failed target=(%s, %s) last_error=%s",
            int(x),
            int(y),
            set_cursor_last_error,
        )
    absolute_move_sent = _send_absolute_mouse_move(user32, x, y)
    if absolute_move_sent and _cursor_is_at_point(user32, x, y, tolerance=CLICK_POSITION_TOLERANCE_PIXELS):
        return True
    if absolute_move_sent:
        dx, dy = _absolute_mouse_coordinates(user32, x, y)
        if _send_absolute_mouse_event_move(user32, dx, dy) and _cursor_is_at_point(
            user32,
            x,
            y,
            tolerance=CLICK_POSITION_TOLERANCE_PIXELS,
        ):
            return True
    current = _current_cursor_position(user32)
    logger.info(
        "auto click cursor position not confirmed target=(%s, %s) current=%s absolute_move_sent=%s",
        int(x),
        int(y),
        current,
        absolute_move_sent,
    )
    return False


def click_screen_point(point, double_click=False, hover_then_click=False):
    if point is None:
        return False
    x, y = point
    if os.name != "nt":
        return False
    user32 = _user32()
    if user32 is None:
        return False
    if not _move_cursor_to_point(user32, x, y):
        return False
    if hover_then_click:
        time.sleep(HOVER_THEN_CLICK_DELAY_SECONDS)
        activated = _activate_window_at_point(user32, x, y)
        logger.info("auto click target window activation point=%s activated=%s", point, activated)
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
