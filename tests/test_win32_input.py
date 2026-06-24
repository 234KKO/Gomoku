from __future__ import annotations

from unittest.mock import patch

from wuziqi_detector.adapters import win32_input


def test_probe_cursor_move_reports_success_and_restores_cursor():
    class FakeUser32:
        def __init__(self):
            self.cursor = [100, 200]

        def SetCursorPos(self, x, y):
            self.cursor = [int(x), int(y)]
            return True

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = self.cursor[0]
            point_ref._obj.y = self.cursor[1]
            return True

        def GetSystemMetrics(self, metric):
            metrics = {
                76: 0,
                77: 0,
                78: 2560,
                79: 1600,
            }
            return metrics[metric]

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.time, "sleep", lambda _seconds: None),
    ):
        result = win32_input.probe_cursor_move(offset=(40, 0), settle_seconds=0)

    assert result.supported
    assert result.start == (100, 200)
    assert result.target == (140, 200)
    assert result.after_set_cursor == (140, 200)
    assert result.moved
    assert result.restored == (100, 200)


def test_probe_cursor_move_reports_last_error_when_cursor_does_not_move():
    class FakeUser32:
        def SetCursorPos(self, _x, _y):
            return False

        def GetCursorPos(self, point_ref):
            point_ref._obj.x = 100
            point_ref._obj.y = 200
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

    class FakeWindll:
        user32 = FakeUser32()

    with (
        patch.object(win32_input.os, "name", "nt"),
        patch.object(win32_input.ctypes, "windll", FakeWindll(), create=True),
        patch.object(win32_input.ctypes, "get_last_error", lambda: 5, create=True),
        patch.object(win32_input.time, "sleep", lambda _seconds: None),
    ):
        result = win32_input.probe_cursor_move(offset=(40, 0), settle_seconds=0)

    assert result.supported
    assert result.start == (100, 200)
    assert result.target == (140, 200)
    assert result.after_set_cursor == (100, 200)
    assert result.after_absolute_move == (100, 200)
    assert not result.moved
    assert not result.set_cursor_succeeded
    assert result.set_cursor_last_error == 5
    assert not result.absolute_move_sent
