from __future__ import annotations

import ctypes
import logging
import os
import time

logger = logging.getLogger(__name__)

INPUT_MOUSE = 0
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
HOVER_THEN_CLICK_DELAY_SECONDS = 0.45
MOUSE_CLICK_HOLD_SECONDS = 0.06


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
