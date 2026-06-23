# Refactor Cleanup Boundaries

Keep `vision/legacy.py` and `detector.py`; they are fallback/runtime dependencies, not dead code.
Cleanup should focus on duplicate helper logic left in `app.py` after service extraction.

Do not remove these UI glue paths in this cleanup pass:

- `app.py::screen_point_for_board_move`
- `app.py::_click_screen_point`
- `app.py::_detect_board_state`
- `app.py::_update_recommendation`
- `app.py::_handle_detection_while_thinking`
- `app.py::_preview_tracker_update`
- `app.py::_accept_tracker_update`
- `app.py::_resolve_pending_finished_recommendation`
