from __future__ import annotations

import ctypes
import logging
import os
import time

logger = logging.getLogger(__name__)

INPUT_MOUSE = 0
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
HOVER_THEN_CLICK_DELAY_SECONDS = 0.45
MOUSE_CLICK_HOLD_SECONDS = 0.06
CURSOR_POSITION_TOLERANCE_PIXELS = 2
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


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
        return user32.SendInput(1, ctypes.byref(input_event), ctypes.sizeof(INPUT)) == 1
    except Exception as exc:
        logger.debug("absolute SendInput move failed: %s", exc)
        return _send_absolute_mouse_event_move(user32, dx, dy)


def _send_absolute_mouse_event_move(user32, dx, dy):
    if not hasattr(user32, "mouse_event"):
        return False
    user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, int(dx), int(dy), 0, 0)
    return True


def _move_cursor_to_point(user32, x, y):
    user32.SetCursorPos(int(x), int(y))
    if _cursor_is_at_point(user32, x, y):
        return True
    absolute_move_sent = _send_absolute_mouse_move(user32, x, y)
    if absolute_move_sent and _cursor_is_at_point(user32, x, y):
        return True
    if absolute_move_sent:
        dx, dy = _absolute_mouse_coordinates(user32, x, y)
        if _send_absolute_mouse_event_move(user32, dx, dy) and _cursor_is_at_point(user32, x, y):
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
    user32 = ctypes.windll.user32
    if hover_then_click:
        activated = _activate_window_at_point(user32, x, y)
        logger.info("auto click target window activation point=%s activated=%s", point, activated)
    if not _move_cursor_to_point(user32, x, y):
        return False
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
