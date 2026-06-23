# Core Application Kernel Progress

## Completed

- Architecture boundary tests: `tests/test_architecture_boundaries.py`
- Domain models: `wuziqi_detector/domain/model.py`
- Domain events: `wuziqi_detector/domain/events.py`
- Ports: `wuziqi_detector/ports/*`
- Application state: `wuziqi_detector/application/state.py`
- Application kernel: `wuziqi_detector/application/kernel.py`
- Services:
  - `wuziqi_detector/services/recommendation/pipeline.py`
  - `wuziqi_detector/services/recommendation/poison_guard.py`
  - `wuziqi_detector/services/sync/board_sync.py`
  - `wuziqi_detector/services/auto_play/policy.py`
- Adapters:
  - `wuziqi_detector/adapters/win32_input.py`
  - `wuziqi_detector/adapters/engine_adapter.py`
  - `wuziqi_detector/adapters/book_repository.py`
- UI extraction:
  - `wuziqi_detector/ui/view_model.py`
  - `wuziqi_detector/ui/settings_dialog.py`
  - `wuziqi_detector/ui/overlays.py`

## Current Compatibility Layer

- `app.py` methods still present:
  - `_compute_recommendation`
  - `_select_non_poisoned_engine_move`
  - `_move_is_poisoned`
  - `_two_ply_candidate_result`
  - `_handle_detection_while_thinking`
  - `_apply_board_change`
  - `_start_recommendation`
  - `_finish_recommendation`
  - `_open_settings_dialog`
- New modules used by `app.py`:
  - `wuziqi_detector/services/recommendation/pipeline.py`
  - `wuziqi_detector/services/recommendation/poison_guard.py`
  - `wuziqi_detector/services/sync/board_sync.py`
  - `wuziqi_detector/ui/settings_dialog.py`
  - `wuziqi_detector/ui/overlays.py`
  - `wuziqi_detector/ui/view_model.py`
  - `wuziqi_detector/adapters/win32_input.py`
  - `wuziqi_detector/application/kernel.py`
- New modules not yet wired into `app.py`:
  - `wuziqi_detector/services/auto_play/policy.py` is covered by tests but still not the only auto-play entrypoint.
  - `wuziqi_detector/adapters/engine_adapter.py` and `wuziqi_detector/adapters/book_repository.py` remain adapter surfaces for later cleanup.

## Remaining High-Risk Areas

- Board sync: `app.py` still owns the final side effects after decision helpers.
- Recommendation threading: `app.py` still owns the queue/thread worker.
- UI state: `app.py` still owns Tk variables and most visible text.

## Recommended Next Tasks

- Continue with Task 24 if you want to move more business coverage out of `tests/test_app.py`.
- Continue with later UI/kernel tasks to reduce the remaining `app.py` surface.
- Keep `tests/test_architecture_boundaries.py` and the full pytest suite as the regression gate.
