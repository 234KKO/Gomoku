# app.py 重构方案（基于 skills/SKILL.md refactoring 流程）

> 目标：在**不改变外部行为**的前提下，拆解 `app.py` 这个 2637 行的巨型文件，把
> `WuziqiDetectorApp` 上帝类的多重职责分离成可独立测试的模块。
> 本方案严格遵循 skill 的 "Small Steps / Test First / One Thing at a Time / Preserve Behavior" 原则。

---

## 1. 现状评估（Identify Refactoring Opportunities）

### 1.1 量化的代码异味

| 指标 | 实测值 | skill 阈值 | 结论 |
|---|---|---|---|
| `app.py` 总行数 | 2637 | 文件 >300 | 严重超标 |
| `WuziqiDetectorApp` 类体 | ~1990 行（645→2637） | 类 >300 | 上帝类 |
| 类方法数 | 87 个 | — | 职责过载 |
| 模块级函数 | 29 个 | — | 已有拆分痕迹 |
| 单方法最长 | `_select_non_poisoned_engine_move` ≈199 行（1778→1977） | 方法 >50 | 超标近 4 倍 |
| 次长方法 | `_open_settings_dialog` ≈108 行、`_compute_recommendation` ≈112 行、`_handle_detection_while_thinking` ≈105 行 | >50 | 多处超标 |
| `logger.` 调用 | 86 处 | — | 散落各处 |
| `tk./ttk.` 引用 | 55 处 | — | UI 与逻辑耦合 |
| `ctypes` 引用 | 18 处 | — | Win32 平台耦合 |

### 1.2 上帝类承担的 6 类职责（应当分离）

`WuziqiDetectorApp` 把以下互不相关的关注点揉在一个 `tk.Tk` 子类里：

1. **UI 构建与事件**：`_build_ui` / `_open_settings_dialog` / `refresh_preview` / `on_*_changed` / 各种 `tk` 变量。
2. **屏幕采集与区域选择**：`select_screen_region` / `capture_tracked_region` / `capture_selected_region` / `ImageGrab`。
3. **视觉编排**：`_detect_board_state` / `_observation_to_detection_result` / `_merge_unknown_stones` / `_reset_vision_lock`。
4. **棋盘状态同步（追踪器胶水）**：`_apply_board_change` / `_try_fast_move_sync` / `_handle_detection_while_thinking` / `_accept_tracker_update` / 一系列 `_is_*` 判定。
5. **推荐/引擎决策管线**：`_compute_recommendation` / `_recommendation_worker` / `_select_non_poisoned_engine_move` / `_two_ply_candidate_result` / `_move_is_poisoned` + 约 20 个模块级 `_analysis_*` / `_*_poison_*` 纯函数。
6. **自动落子（Win32）**：`click_screen_point` / `_send_mouse_button_event` / `_activate_window_at_point` / `INPUT`/`MOUSEINPUT`/`POINT` ctypes 结构。

> **核心判断**：职责 5（决策管线）与职责 6（Win32 点击）几乎是纯逻辑/纯平台代码，
> 与 Tk 无本质耦合，是**最安全、收益最高**的首批抽取目标。职责 1（UI）耦合最深，放到最后。

---

## 2. 安全网评估（Verify Test Coverage —— 这是 skill 的 Red Flag 检查）

skill 明确要求："No test coverage exists" 是必须升级/暂停的红旗。本项目**不触发**该红旗：

- 全仓 **295 个测试函数**，`tests/test_app.py` 单文件 **3134 行**。
- 测试通过 `WuziqiDetectorApp.__new__(WuziqiDetectorApp)` 构造对象，**绕过 `tk.Tk.__init__`**，
  直接给属性赋值后调用业务方法。这意味着：
  - 业务逻辑**已经**和 Tk 运行时解耦（测试不开窗口）。
  - 抽取出的新模块只要保持方法签名/属性名，现有测试**几乎零改动**即可复用，是天然的回归基线。
- 关键路径有专项测试：`test_board_tracker.py`(419)、`test_game_logic.py`(402)、
  `test_engine.py`(255)、`test_screen_capture.py`(47)、`test_vision_*`。

**基线动作（开工前必须执行一次并记录绿色）：**

```powershell
python -m pytest -q          # 记录通过数（记忆中近期为 349~358 passed）
```

> 风险提示：当前工作树可能含**未提交**的视觉修复改动（见 MEMORY.md 用户策略：只在明确要求时提交）。
> 重构前应先与用户确认：是否先把现有未提交改动单独提交/落盘，再开始重构，避免两类改动混在一起难以回滚。

---

## 3. 目标结构（Plan the Refactoring）

保持 `app.py` 作为**装配入口**（thin entry point），把逻辑下沉到 `wuziqi_detector/` 下的新模块：

```
app.py                         # 仅保留：main()、WuziqiDetectorApp(tk.Tk) 装配 + UI 事件转发
wuziqi_detector/
  app_helpers.py        (新)   # 29 个模块级纯函数中与 Tk 无关的部分（format_*, _analysis_*, _*_candidates）
  platform/
    win32_input.py      (新)   # POINT/MOUSEINPUT/INPUT、click_screen_point、_send_mouse_button_event、DPI awareness
  recommendation/
    pipeline.py         (新)   # _compute_recommendation 主干（纯函数化，传入 engine/settings/board）
    poison_guard.py     (新)   # _select_non_poisoned_engine_move / _two_ply_candidate_result / _move_is_poisoned
  sync/
    board_sync.py       (新)   # _apply_board_change / _try_fast_move_sync / _handle_detection_while_thinking 等胶水判定
  ui/
    settings_dialog.py  (新)   # _open_settings_dialog（108 行）独立出去
    overlays.py         (移动) # ScreenSelectionOverlay / BoardQuadCalibrationOverlay
```

> 说明：决策管线建议做成**接收依赖参数的纯函数/小类**（engine、settings、board、move_history 入参，
> 返回 `(move, source, status, ...)`），不再读 `self.*`。这正是 skill 的
> "Extract Class + Move Method + Introduce Pipeline Interface" 组合。

---

## 4. 分阶段执行计划（Safe Refactoring Workflow）

每个阶段 = 一个可独立提交的 checkpoint。**每步之后跑全量 pytest，绿了才提交，红了立即 `git checkout` 回退**（skill 第 4 节）。
按"风险从低到高、依赖从叶到根"排序：

### 阶段 0 · 准备（无代码改动）
- [ ] 跑基线 `pytest -q`，记录通过数。
- [ ] 与用户确认未提交改动的处理方式。
- [ ] 建一个重构分支（如 `refactor/split-app`）。
- **风险：极低。**

### 阶段 1 · 抽取 Win32 输入层 → `platform/win32_input.py`
- 移动 `POINT/MOUSEINPUT/_INPUT_UNION/INPUT`、`_activate_window_at_point`、
  `_send_mouse_button_event`、`click_screen_point`、`enable_windows_dpi_awareness`。
- `app.py` 改为 `from wuziqi_detector.platform.win32_input import click_screen_point, ...`。
- **依赖方向干净**（这些函数不读 `self`）。`test_app.py` 里对 `screen_point_for_board_move`/`click` 的引用按新路径调整或在 `app.py` 重导出。
- **风险：低。** 纯函数搬家；唯一注意点是测试 import 路径与 monkeypatch 目标。

### 阶段 2 · 抽取无 Tk 依赖的模块级 helper → `app_helpers.py`
- 移动 `format_move_sequence`、`format_analysis_summary`、`_analysis_*`、
  `_forced_*`、`_*_candidates`、`_append_move_history`、`_is_empty_board_point` 等纯函数。
- `app.py` 重导出以兼容 `from app import format_analysis_summary` 这类现有测试 import。
- **风险：低。** 纯函数，已有专项测试覆盖语义。

### 阶段 3 · 抽取毒手自检 → `recommendation/poison_guard.py`
- 把 `_select_non_poisoned_engine_move`(199行)、`_two_ply_candidate_result`、
  `_move_is_poisoned` 改写为接收 `(board, own_color, engine, settings, ..., deadline)` 的函数，
  **顺便用 skill 的 Extract Method 把 199 行长方法拆成 3~4 个 <50 行子函数**。
- `WuziqiDetectorApp` 保留薄包装方法委托过去，避免动 `test_app.py` 调用点。
- **风险：中。** 逻辑最复杂、含 two-ply 搜索与超时预算；务必逐函数搬、每搬一个跑一次相关测试。

### 阶段 4 · 抽取决策管线 → `recommendation/pipeline.py`
- 把 `_compute_recommendation`(112行) 主干变成纯函数 `compute_recommendation(deps)`，
  内部调用阶段 3 的 poison_guard、`opening_book`、`tactical_recommendation`、`anti_book`。
- `app.py` 的 `_recommendation_worker` 只负责线程/队列，调用纯函数。
- **风险：中。** 这是对战核心；保留 `_recommendation_worker` 的线程与 `request_id` 失效逻辑不动。

### 阶段 5 · 抽取棋盘同步胶水 → `sync/board_sync.py`
- 移动/纯函数化 `_apply_board_change`、`_try_fast_move_sync`、
  `_handle_detection_while_thinking`(105行)、各 `_is_*` 判定。
- 这层读写较多 `self.*` 状态，建议先**引入参数对象**（把 `own_color/board/change/tracker` 等打包）
  再外移，降低耦合（skill: Introduce Parameter Object）。
- **风险：中高。** 与 MEMORY.md 记录的"视觉同步/轮次反转"历史 bug 区域重叠，回归测试必须全绿且重点盯 `test_board_tracker.py`。

### 阶段 6 · 抽取 UI 对话框/overlay → `ui/`
- 移动 `_open_settings_dialog`(108行)、两个 Overlay 类。
- **风险：中。** 纯 UI，测试覆盖较弱，需手动 smoke（`python app.py` 开窗点一遍设置/框选/标定）。

### 阶段 7 · 收尾
- `app.py` 应回落到 ~400~600 行的装配层。
- 跑全量 pytest + lint + 手动 smoke。
- **风险：低。**

---

## 5. 风险评估汇总（skill: When to Stop / Red Flags）

| 风险项 | 等级 | 说明 | 缓解措施 |
|---|---|---|---|
| 测试 import / monkeypatch 路径断裂 | 中 | `test_app.py` 大量 `from app import ...` 与 `monkeypatch.setattr(app_module, ...)`；搬家后目标对象变了 | 在 `app.py` **重导出**被移动符号；monkeypatch 改指新模块；分阶段小步搬 |
| 线程 / 队列时序行为 | 中 | 推荐走后台线程 + `request_id` 失效 + `after(100)` 轮询 | 阶段 4 只搬纯逻辑，**线程骨架留在 app.py 不动** |
| 视觉同步/轮次反转回归 | 高 | MEMORY.md 记录此处反复出问题，且为同源 bug 高发区 | 阶段 5 单独成 checkpoint；改前后都 `grep reason= logs`；`test_board_tracker.py` 必须全绿 |
| UI 行为无自动化覆盖 | 中 | overlay/设置对话框靠人工验证 | 阶段 6 后手动 smoke 一轮全功能 |
| 未提交工作树改动混入 | 中 | 现有视觉修复尚未提交 | 阶段 0 先确认/隔离这些改动 |
| Win32 平台特定代码 | 低 | ctypes 结构仅 Windows | 仅搬家不改逻辑；保持同名导出 |
| 行为漂移（最严重） | — | 重构禁止改变外部行为 | 每阶段全量 pytest 绿 + 提交；红则立即回退 |

**必须暂停并升级（skill Red Flags）的情形：**
- 某阶段测试出现**预期外**失败且非简单 import 问题 → 立即 `git checkout` 回退该步，先诊断。
- 范围超出本计划（例如想顺手改算法/改协议）→ 停手，单独立项。
- 阶段 5 若触发任何"右板不同步/思考反色"症状 → 按 MEMORY.md 调试套路先查日志，不在重构中夹带行为修改。

---

## 6. 预期收益

- `app.py`：2637 → ~500 行装配层；最长方法 199 → <50 行。
- 决策管线、毒手自检、Win32 输入成为**可单测的独立模块**，不再需要 `__new__` 绕过 Tk。
- 职责单一化后，MEMORY.md 里那类"同源 bug"更易定位（同步逻辑集中在 `sync/`）。
- 外部行为零变化，295 个测试持续作为回归基线。
