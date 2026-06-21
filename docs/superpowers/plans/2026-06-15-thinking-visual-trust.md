# 思考期视觉可信门实现计划

> **给执行代理的要求：** 实施本计划时必须使用 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans`。任务使用复选框跟踪。

**目标：** 引擎思考期间继续检测棋盘区域；真实棋盘变化要打断旧思考；遮挡、低置信等临时视觉不可信不打断思考，但结果必须等可信棋盘帧复核后才能显示或自动落子。

**架构：** 不改视觉后端。ONNX 保留为可选实验后端，当前稳定主线仍是四角标定后的规则识别，legacy OpenCV 继续作为兜底。修复集中在 `app.py` 的状态协调：把“真实棋盘变化”和“思考期间视觉不可信”拆开处理，并把已完成的推荐结果暂存到可信帧确认之后再放行。

**技术栈：** Python、Tkinter 状态、NumPy 棋盘快照、pytest、现有 `BoardTracker`、`BoardDetectionResult` 测试辅助对象。

---

## 文件范围

- 修改 `app.py`
  - 新增思考期视觉可信状态。
  - 在每轮思考开始时保存棋盘快照。
  - 思考期间遇到不可信视觉帧时标记“结果需复核”，但不取消引擎线程。
  - 引擎结果回来后，如果期间发生过视觉不可信，则暂存结果，不展示为有效推荐，不自动点击。
  - 下一次真实 `BoardTracker` 接受可信帧后，若棋盘仍等于思考快照，则放行暂存结果；若棋盘已变，则丢弃旧结果并按当前棋盘重新思考。
- 修改 `tests/test_app.py`
  - 覆盖遮挡期间继续思考、结果暂存、可信帧恢复、棋盘变化丢弃旧结果、自动落子安全。
- 修改 `README.md`
  - 明确 ONNX 是 opt-in 实验后端，不是当前默认稳定路径。
- 不修改 `wuziqi_detector/vision/*`。
- 不删除 ONNX 模型文件或 ONNX 后端代码。

---

### Task 1：新增思考期视觉可信状态

**文件：**
- 修改：`app.py`
- 测试：`tests/test_app.py`

- [ ] **Step 1：先写失败测试**

在 `tests/test_app.py` 中加入：

```python
def test_app_initializes_thinking_visual_trust_state():
    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)

    app._init_thinking_visual_trust_state()

    assert app.thinking_visual_untrusted is False
    assert app.thinking_untrusted_reason is None
    assert app.pending_finished_recommendation is None
    assert app.thinking_board_snapshot is None
```

- [ ] **Step 2：运行测试，确认失败**

```powershell
python -m pytest tests\test_app.py::test_app_initializes_thinking_visual_trust_state -q
```

预期：失败，提示 `_init_thinking_visual_trust_state` 不存在。

- [ ] **Step 3：实现初始化方法**

在 `app.py` 的 `WuziqiDetectorApp` 类里加入：

```python
    def _init_thinking_visual_trust_state(self):
        self.thinking_visual_untrusted = False
        self.thinking_untrusted_reason = None
        self.pending_finished_recommendation = None
        self.thinking_board_snapshot = None
```

在 `__init__` 中 `self.pending_recommendation = None` 后调用：

```python
        self.pending_recommendation = None
        self._init_thinking_visual_trust_state()
        self.recommendation_results = queue.Queue()
```

- [ ] **Step 4：运行测试，确认通过**

```powershell
python -m pytest tests\test_app.py::test_app_initializes_thinking_visual_trust_state -q
```

预期：通过。

---

### Task 2：每轮思考开始时重置可信状态并保存棋盘快照

**文件：**
- 修改：`app.py`
- 测试：`tests/test_app.py`

- [ ] **Step 1：先写失败测试**

在 `tests/test_app.py` 中加入：

```python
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
```

- [ ] **Step 2：运行测试，确认失败**

```powershell
python -m pytest tests\test_app.py::test_start_recommendation_resets_visual_trust_and_snapshots_board -q
```

预期：失败，因为 `_start_recommendation` 还没有重置新状态，也没有保存快照。

- [ ] **Step 3：更新 `_start_recommendation`**

在 `app.py` 的 `_start_recommendation` 内，取消旧思考之后、递增 `recommendation_request_id` 之前加入：

```python
        self.thinking_visual_untrusted = False
        self.thinking_untrusted_reason = None
        self.pending_finished_recommendation = None
        self.thinking_board_snapshot = board.copy()
```

- [ ] **Step 4：运行测试，确认通过**

```powershell
python -m pytest tests\test_app.py::test_start_recommendation_resets_visual_trust_and_snapshots_board -q
```

预期：通过。

---

### Task 3：思考中遇到不可信视觉帧时只标记，不取消思考

**文件：**
- 修改：`app.py`
- 测试：`tests/test_app.py`

- [ ] **Step 1：先写失败测试**

在 `tests/test_app.py` 中加入：

```python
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
```

- [ ] **Step 2：运行测试，确认失败**

```powershell
python -m pytest tests\test_app.py::test_update_recommendation_marks_visual_untrusted_while_thinking_on_rejected_preview -q
```

预期：失败，因为当前不会记录思考中视觉不可信。

- [ ] **Step 3：加入标记方法**

在 `app.py` 中加入：

```python
    def _mark_thinking_visual_untrusted(self, reason):
        self.thinking_visual_untrusted = True
        self.thinking_untrusted_reason = reason or "untrusted_board_observation"
```

在 `_handle_detection_while_thinking()` 的：

```python
        if not tracker_update.accepted:
```

分支里，紧跟 `self.thinking_board_change_candidate = None` 后加入：

```python
            self._mark_thinking_visual_untrusted(tracker_update.reason)
```

不要在 `_is_stable_eligible_thinking_change(...) == False` 分支设置该标志。那个分支代表“变化不适合稳定确认”，不一定代表视觉不可信。

- [ ] **Step 4：运行测试，确认通过**

```powershell
python -m pytest tests\test_app.py::test_update_recommendation_marks_visual_untrusted_while_thinking_on_rejected_preview -q
```

预期：通过。

---

### Task 4：视觉不可信期间完成的推荐结果先暂存

**文件：**
- 修改：`app.py`
- 测试：`tests/test_app.py`

- [ ] **Step 1：先写失败测试**

在 `tests/test_app.py` 中加入：

```python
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
```

- [ ] **Step 2：运行测试，确认失败**

```powershell
python -m pytest tests\test_app.py::test_finish_recommendation_holds_result_after_untrusted_visual_frame -q
```

预期：失败，因为当前 `_finish_recommendation` 会直接接受结果。

- [ ] **Step 3：更新 `_finish_recommendation`**

在 `_finish_recommendation()` 中，过期 request 检查之后、`thinking_board_change_candidate` 守卫之前加入：

```python
        if self.__dict__.get("thinking_visual_untrusted"):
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
```

该分支不能调用 `_maybe_auto_play_recommendation()`。

- [ ] **Step 4：运行测试，确认通过**

```powershell
python -m pytest tests\test_app.py::test_finish_recommendation_holds_result_after_untrusted_visual_frame -q
```

预期：通过。

---

### Task 5：可信帧恢复且棋盘未变时放行暂存结果

**文件：**
- 修改：`app.py`
- 测试：`tests/test_app.py`

- [ ] **Step 1：先写失败测试**

在 `tests/test_app.py` 中加入：

```python
def test_update_recommendation_accepts_held_result_when_trusted_board_matches_snapshot():
    class FakeColorVar:
        def get(self):
            return "black"

    class FakeBoolVar:
        def get(self):
            return True

    class FakeStatus:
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
```

- [ ] **Step 2：运行测试，确认失败**

```powershell
python -m pytest tests\test_app.py::test_update_recommendation_accepts_held_result_when_trusted_board_matches_snapshot -q
```

预期：失败，因为当前没有暂存结果放行逻辑。

- [ ] **Step 3：提取推荐结果接受逻辑**

在 `app.py` 中，把 `_finish_recommendation()` 末尾“设置 `recommended_move`、写 UI、调用 `_maybe_auto_play_recommendation`、刷新预览”的逻辑提取为：

```python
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
```

然后在 `_finish_recommendation()` 正常接受路径改成：

```python
        self._accept_finished_recommendation(result)
```

- [ ] **Step 4：新增暂存结果复核方法**

在 `app.py` 中加入：

```python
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
```

在 `_update_recommendation()` 中，真实 tracker 接受后，调用 `_release_auto_play_pending_if_observed(...)` 后加入：

```python
        if self._resolve_pending_finished_recommendation(board):
            self.previous_board = board.copy()
            return
```

该调用必须放在 `_apply_board_change(...)` 之前。

- [ ] **Step 5：运行测试，确认通过**

```powershell
python -m pytest tests\test_app.py::test_update_recommendation_accepts_held_result_when_trusted_board_matches_snapshot -q
```

预期：通过。

---

### Task 6：可信帧恢复但棋盘已变时丢弃暂存结果并重算

**文件：**
- 修改：`app.py`
- 测试：`tests/test_app.py`

- [ ] **Step 1：先写失败测试**

在 `tests/test_app.py` 中加入：

```python
def test_update_recommendation_discards_held_result_when_trusted_board_changed_and_recomputes():
    class FakeColorVar:
        def get(self):
            return "black"

    app = WuziqiDetectorApp.__new__(WuziqiDetectorApp)
    app.own_color_var = FakeColorVar()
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
```

- [ ] **Step 2：运行测试，确认失败或确认缺口**

```powershell
python -m pytest tests\test_app.py::test_update_recommendation_discards_held_result_when_trusted_board_changed_and_recomputes -q
```

预期：在 Task 5 尚未正确连通正常重算路径时失败。

- [ ] **Step 3：确认 `_update_recommendation()` 只在放行暂存结果时提前返回**

真实 tracker 接受后的路径应保持：

```python
        if self._resolve_pending_finished_recommendation(board):
            self.previous_board = board.copy()
            return
        self.thinking_board_change_candidate = None
        self._apply_board_change(board, change, own_color, sync_state=False)
        self.previous_board = board.copy()
```

当 `_resolve_pending_finished_recommendation(board)` 返回 `False` 时，必须继续走 `_apply_board_change(...)`，从而触发新棋盘重算。

- [ ] **Step 4：运行测试，确认通过**

```powershell
python -m pytest tests\test_app.py::test_update_recommendation_discards_held_result_when_trusted_board_changed_and_recomputes -q
```

预期：通过。

---

### Task 7：取消、重置、新局时清理暂存状态

**文件：**
- 修改：`app.py`
- 测试：`tests/test_app.py`

- [ ] **Step 1：先写失败测试**

在 `tests/test_app.py` 中加入：

```python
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
```

- [ ] **Step 2：运行测试，确认失败**

```powershell
python -m pytest tests\test_app.py::test_cancel_recommendation_clears_visual_trust_and_held_result -q
```

预期：失败，因为 `_cancel_recommendation` 还没有清理新字段。

- [ ] **Step 3：实现清理方法并接入重置路径**

在 `app.py` 中加入：

```python
    def _clear_thinking_visual_trust_state(self):
        self.thinking_visual_untrusted = False
        self.thinking_untrusted_reason = None
        self.pending_finished_recommendation = None
        self.thinking_board_snapshot = None
```

在以下方法中调用：

```python
self._clear_thinking_visual_trust_state()
```

调用位置：

- `_cancel_recommendation()` 中，`self.thinking_board_change_candidate = None` 后。
- `_reset_recommendation_state_for_new_game()` 中。
- `open_image()` 中清理旧棋盘状态时。
- `select_screen_region()` 中清理旧棋盘状态时。
- `on_color_changed()` 中。

不要在 `_finish_recommendation()` 的“暂存结果”分支里调用该清理方法。

- [ ] **Step 4：运行测试，确认通过**

```powershell
python -m pytest tests\test_app.py::test_cancel_recommendation_clears_visual_trust_and_held_result -q
```

预期：通过。

---

### Task 8：文档说明 ONNX 保留为 opt-in 实验后端

**文件：**
- 修改：`README.md`

- [ ] **Step 1：更新 README**

在 `README.md` 的 ONNX 章节加入：

```markdown
The ONNX backend is experimental and opt-in. The recommended default path for the current stable desktop workflow is calibrated rule vision from a saved board quad, with legacy OpenCV as fallback. State synchronization, obstruction handling, and auto-play safety are backend-agnostic and consume the unified board observation output.
```

- [ ] **Step 2：确认 ONNX 代码未被删除**

```powershell
rg -n "OnnxPatchVision|WUZIQI_USE_ONNX_VISION|board_state_patch_v1.onnx" wuziqi_detector README.md tests
```

预期：仍能看到 `wuziqi_detector/vision/engine.py`、ONNX 测试和 README 中的相关引用。

---

### Task 9：回归测试

**文件：**
- 测试：`tests/test_app.py`
- 测试：`tests/test_board_tracker.py`
- 测试：视觉后端相关测试

- [ ] **Step 1：运行 app 状态机测试**

```powershell
python -m pytest tests\test_app.py -q
```

预期：通过。

- [ ] **Step 2：运行 tracker 测试**

```powershell
python -m pytest tests\test_board_tracker.py -q
```

预期：通过。

- [ ] **Step 3：运行视觉后端测试**

```powershell
python -m pytest tests\test_vision_legacy.py tests\test_vision_calibrated_rule.py tests\test_vision_onnx_backend.py -q
```

预期：通过。

- [ ] **Step 4：运行全量测试**

```powershell
python -m pytest -q
```

预期：通过。

- [ ] **Step 5：编译检查**

```powershell
python -m py_compile app.py wuziqi_detector\board_tracker.py wuziqi_detector\game_logic.py wuziqi_detector\vision\engine.py
```

预期：无输出，退出码为 0。

---

## 自审结果

- 覆盖需求：计划覆盖思考期间继续检测、遮挡不打断思考、真实棋盘变化打断旧思考、暂存结果复核、自动落子安全、重置清理、ONNX 保留为实验后端。
- 占位检查：没有未展开的任务；每个代码改动都有目标文件、代码片段、测试命令。
- 命名一致：新增字段统一为 `thinking_visual_untrusted`、`thinking_untrusted_reason`、`pending_finished_recommendation`、`thinking_board_snapshot`。
- 范围控制：`detect_fast_move_event()` 置信度审计、稳定帧增加最短时间属于后续独立计划，不混入本次状态机修复。
