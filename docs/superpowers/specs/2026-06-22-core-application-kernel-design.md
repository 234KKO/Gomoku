# 核心应用内核解耦设计

## 背景

当前项目的主要维护痛点不是单个文件过长，而是功能边界不稳定。`app.py` 同时承担 Tk UI、屏幕采集、视觉识别编排、棋盘同步、推荐决策、引擎调用、自动落子和状态展示。结果是改推荐会碰到 UI 状态，改视觉会影响轮次判断，改自动点击又可能牵动推荐完成流程。

本设计选择“方案 C：重建核心应用内核，UI 最后接入”。目标是先建立一个纯 Python 的应用内核，让 UI 只发送命令、展示状态；视觉、引擎、Win32 点击、文件系统等外部世界通过适配器接入。迁移过程必须保持现有外部行为不变，旧 `WuziqiDetectorApp` 在过渡期作为兼容门面存在。

## 目标

- 建立稳定的核心应用内核，集中管理棋局状态、检测结果、推荐流程、思考状态和自动落子流程。
- 让 UI、视觉、引擎、屏幕采集、Win32 点击、开局库文件访问通过明确接口接入内核。
- 让领域逻辑和业务服务脱离 Tk、PIL、cv2、ctypes、真实 Rapfi 进程和文件系统。
- 把 `tests/test_app.py` 中的业务测试逐步迁移到 domain、service、application 测试，最终 `test_app.py` 只覆盖 UI glue 和兼容门面。
- 支持长期分阶段迁移，每个阶段都能独立回归、独立回退。

## 非目标

- 不在本设计阶段修改运行代码。
- 不重写视觉算法、推荐算法或引擎协议。
- 不改变用户可见行为、按钮文案、默认配置、棋盘坐标语义或自动落子策略。
- 不一次性删除 `app.py` 中的旧方法。迁移期保留薄包装方法，避免测试和调用点大面积断裂。
- 不引入大型框架。标准库 dataclass、Protocol、Queue/threading 以及现有依赖足够。

## 总体架构

目标依赖方向如下：

```text
ui/
  Tk 控件、弹窗、预览、状态文字
  只发送命令、渲染状态
  ↓
application/
  核心应用内核、命令处理、事件流、生命周期编排
  管理 request_id、thinking、pending move、最新棋盘快照
  ↓
services/
  推荐服务、棋盘同步服务、自动落子策略、视觉结果转换
  依赖 domain 和端口接口
  ↓
domain/
  棋盘、落子、颜色、棋局快照、同步结果、推荐结果、应用状态
  不依赖 UI、cv2、PIL、ctypes、文件系统、真实进程

adapters/
  vision、engine、screen_capture、win32_input、book_repository
  实现 application/services 需要的端口接口
```

依赖规则：

- `domain` 不 import `application`、`services`、`adapters`、`ui`。
- `services` 可以 import `domain`，可以依赖端口 Protocol，不 import Tk。
- `application` 可以 import `domain`、`services` 和端口 Protocol，不 import Tk 组件。
- `ui` 可以 import `application`，不直接 import 引擎、Win32 点击、视觉算法细节。
- `adapters` 可以 import 外部库和基础设施实现，但不反向调用 UI。
- 旧 `app.py` 在迁移期可以作为组合根和兼容层，最终只负责创建 UI、创建适配器、连接内核。

## 目标模块

### `wuziqi_detector/domain/`

职责：定义纯领域模型和无副作用规则。

建议文件：

- `model.py`
  - `Move`
  - `ColoredMove`
  - `BoardSnapshot`
  - `DetectionSnapshot`
  - `RecommendationResult`
  - `AutoPlayDecision`
  - `ThinkingState`
- `rules.py`
  - 迁入现有 `game_logic.py` 中与 UI 无关的规则，或先由 `rules.py` 重导出旧函数。
- `events.py`
  - `BoardDetected`
  - `RecommendationStarted`
  - `RecommendationFinished`
  - `BoardSyncChanged`
  - `AutoPlayRequested`
  - `AutoPlaySkipped`

`domain` 中的数据结构应使用不可变或低副作用风格。棋盘数组如果继续使用 `np.ndarray`，边界处必须 copy，避免外部修改内核状态。

### `wuziqi_detector/ports/`

职责：定义核心内核需要的抽象能力。

建议文件：

- `vision.py`
  - `VisionPort.observe(image) -> DetectionSnapshot`
- `engine.py`
  - `AnalysisEnginePort.analyze(board, own_color, settings, timeout_ms, move_history, time_left_ms) -> EngineAnalysis`
  - `EngineFactoryPort.get(engine_path) -> AnalysisEnginePort | None`
- `input.py`
  - `BoardClickPort.click(point, mode) -> None`
- `capture.py`
  - `ScreenCapturePort.capture_region(region) -> CapturedImage`
- `books.py`
  - `OpeningBookPort.find_move(board, own_color, move_history) -> Move | None`
  - `AntiBookPort.blocks(move_history, move) -> bool`

端口只描述应用需要什么，不暴露具体库细节。例如 Win32 结构体、Rapfi 进程、PIL 图片对象不应泄漏到服务层。

### `wuziqi_detector/services/`

职责：承载可测试业务服务。

建议文件：

- `recommendation/pipeline.py`
  - 迁入 `_compute_recommendation` 的核心决策。
  - 输入显式参数或 `RecommendationContext`。
  - 输出 `RecommendationResult`。
- `recommendation/poison_guard.py`
  - 迁入 `_select_non_poisoned_engine_move`、`_two_ply_candidate_result`、`_move_is_poisoned`。
  - 直接依赖 `AnalysisEnginePort`，不依赖 `WuziqiDetectorApp`。
- `sync/board_sync.py`
  - 迁入 `_apply_board_change`、`_try_fast_move_sync`、`_handle_detection_while_thinking` 中的判定逻辑。
  - 状态更新先通过返回值表达，应用层再提交到内核状态。
- `auto_play/policy.py`
  - 判断是否应该自动点击、是否等待确认、是否释放 pending move。
  - 不执行真实点击。
- `vision/state_mapper.py`
  - 把视觉 observation 转成内核 `DetectionSnapshot`。

服务层禁止直接改 UI 变量。需要展示的信息返回给 application，由 UI 渲染。

### `wuziqi_detector/application/`

职责：核心应用内核和流程编排。

建议文件：

- `kernel.py`
  - `ApplicationKernel`
  - 处理命令：`load_image`、`detect_current_image`、`observe_board`、`start_recommendation`、`finish_recommendation`、`toggle_auto_play`、`confirm_auto_move`
  - 发布事件或返回 `KernelUpdate`
- `state.py`
  - `ApplicationState`
  - `RecommendationState`
  - `CaptureState`
  - `UiViewState`
- `commands.py`
  - `LoadImageCommand`
  - `ObserveBoardCommand`
  - `StartRecommendationCommand`
  - `RecommendationFinishedCommand`
  - `AutoPlayTickCommand`
- `scheduler.py`
  - 线程、队列、request_id、取消逻辑的抽象包装。
  - 初期可以只把现有线程骨架留在 `app.py`，后续再迁入。

`ApplicationKernel` 是长期目标中的核心对象。它不继承 Tk，也不直接调用 `after()`、`messagebox`、`ImageTk`。UI 负责把按钮点击转换成命令，把内核返回的状态转换成控件显示。

### `wuziqi_detector/adapters/`

职责：隔离外部世界。

建议文件：

- `vision_adapter.py`
  - 包装现有 `VisionEngine`、`detect_board`、`sample_board_state`。
- `engine_adapter.py`
  - 包装 `PersistentGomocupEngine`、`apply_engine_settings_to_config_file`。
- `screen_capture_adapter.py`
  - 包装 `ImageGrab`、`crop_scaled_region`、`pil_image_to_bgr`。
- `win32_input.py`
  - 包装 ctypes 和点击策略。
- `book_repository.py`
  - 包装开局库、反谱库和缓存。

适配器允许“脏”，但脏代码必须停在边界内。

### `wuziqi_detector/ui/`

职责：Tk UI 和渲染。

建议文件：

- `tk_app.py`
  - 最终的 Tk 根窗口。
- `settings_dialog.py`
  - 设置弹窗。
- `overlays.py`
  - 屏幕框选和棋盘四点标定 overlay。
- `view_model.py`
  - 把 `UiViewState` 转成文案、按钮启用状态、预览输入。

迁移期可以先保留 `app.py`，后续再把 `WuziqiDetectorApp` 移入 `ui/tk_app.py`。

## 核心应用内核

`ApplicationKernel` 是方案 C 的关键。它持有应用状态，接受命令，返回新的状态和事件。

建议接口形态：

```python
class ApplicationKernel:
    def __init__(self, services: ApplicationServices, initial_state: ApplicationState | None = None):
        ...

    def handle(self, command: ApplicationCommand) -> KernelUpdate:
        ...

    @property
    def state(self) -> ApplicationState:
        ...
```

`KernelUpdate` 包含：

- 更新后的 `ApplicationState`
- 给 UI 渲染的 `UiViewState`
- 需要执行的副作用请求，例如 `StartEngineAnalysis`、`ClickBoardPoint`、`CaptureRegion`
- 日志事件或诊断信息

内核本身不直接执行副作用。比如自动落子流程中，内核只产出 `ClickBoardPoint(move, mode)`，由 UI 或 adapter runner 调用 `BoardClickPort`。

## 状态归属

现有 `WuziqiDetectorApp` 中的状态需要逐步搬到 `ApplicationState`。归属建议如下：

| 当前状态 | 目标归属 | 说明 |
|---|---|---|
| `previous_board` | `ApplicationState.board.current` | 内核可信棋盘 |
| `move_history` | `ApplicationState.board.move_history` | 内核维护 |
| `board_tracker` | `BoardSyncService` 或 `ApplicationState.sync` | 可先保留实例，后续封装 |
| `recommended_move` | `ApplicationState.recommendation.move` | UI 只读 |
| `recommendation_source` | `UiViewState.recommendation_source` | 由结果映射 |
| `recommendation_note` | `UiViewState.status_note` | UI 文案不进领域层 |
| `recommendation_in_progress` | `RecommendationState.in_progress` | 内核维护 |
| `recommendation_request_id` | `RecommendationState.request_id` | scheduler/application 维护 |
| `pending_recommendation` | `RecommendationState.pending_result` | 内核维护 |
| `auto_play_pending_move` | `ApplicationState.auto_play.pending_move` | 自动落子策略维护 |
| `auto_played_request_id` | `ApplicationState.auto_play.played_request_id` | 自动落子策略维护 |
| `thinking_visual_untrusted` | `ApplicationState.thinking.visual_untrusted` | 内核维护 |
| `thinking_board_snapshot` | `ApplicationState.thinking.board_snapshot` | 内核维护 |
| `locked_board_detection` | `CaptureState` 或 `VisionSessionState` | 视觉适配层状态 |
| Tk `StringVar` / `BooleanVar` | UI 层 | 不进入内核 |

规则：业务状态只放一处。UI 变量是渲染缓存，不是业务真相。

## 主要流程

### 检测流程

```text
UI 点击检测
  -> ApplicationKernel.handle(DetectRequested)
  -> 返回 CaptureRegion 或 UseLoadedImage 请求
  -> adapter 取得图像和视觉 observation
  -> ApplicationKernel.handle(BoardObserved)
  -> BoardSyncService 计算可信棋盘变化
  -> 更新 ApplicationState
  -> 返回 UiViewState 和可能的 StartRecommendation 请求
```

### 推荐流程

```text
ApplicationKernel 判断轮到我方且需要推荐
  -> 返回 StartEngineAnalysis(request_id, board, settings, move_history)
  -> scheduler 后台运行 RecommendationService
  -> 完成后发送 RecommendationFinished(request_id, result)
  -> ApplicationKernel 丢弃过期 request_id
  -> 保存推荐结果
  -> AutoPlayPolicy 判断是否请求点击
```

### 思考期间棋盘变化

```text
BoardObserved while recommendation in progress
  -> BoardSyncService 判断是否可信变化
  -> 不可信：标记 visual_untrusted，保留或挂起推荐结果
  -> 可信且与 thinking snapshot 一致：继续思考
  -> 可信且棋盘已变化：取消旧推荐，提交棋盘变化，必要时重新推荐
```

这一段是历史高风险区。迁移时先保留现有行为，使用测试锁住每个分支。

### 自动落子流程

```text
RecommendationFinished
  -> AutoPlayPolicy 判断是否启用、是否我方回合、是否已有 pending move
  -> 产出 ClickBoardPoint 或 AutoPlaySkipped
  -> adapter 执行点击
  -> ApplicationKernel 记录 pending move
  -> 后续 BoardObserved 确认 pending move 后释放
```

策略和执行分离：policy 决定该不该点，adapter 负责怎么点。

## 迁移阶段

### 阶段 0：基线和隔离

- 跑 `python -m pytest -q` 记录基线。
- 确认当前未跟踪数据、图片、文档是否纳入本轮工作。
- 后续每阶段独立提交，失败立即回退该阶段。

验收：

- 测试基线明确。
- 工作树边界明确。

### 阶段 1：建立目录和端口

- 新增 `domain/`、`ports/`、`application/`、`services/`、`adapters/` 目录。
- 只加入 dataclass、Protocol 和空实现所需的最小结构。
- 不迁移复杂逻辑。

验收：

- `domain` 不依赖外部库。
- 新增结构有轻量测试。
- 现有测试全绿。

### 阶段 2：引入 ApplicationState 和 UiViewState

- 把当前散落在 `WuziqiDetectorApp` 的业务状态映射成 `ApplicationState`。
- UI 仍保留旧属性，但从内核状态同步。
- 先做只读镜像，再逐步让内核成为状态真相。

验收：

- 旧 UI 行为不变。
- 新状态对象可以独立测试。

### 阶段 3：推荐服务内核化

- 把 `_compute_recommendation` 迁入 `RecommendationService`。
- 把 `_select_non_poisoned_engine_move` 迁入 `PoisonGuardService`。
- `app.py` 保留同名薄包装方法，委托新服务。

验收：

- `tests/test_app.py` 中推荐相关测试仍通过。
- 新增直接测试覆盖毒手自检关键分支。
- 推荐服务不 import Tk。

### 阶段 4：棋盘同步服务内核化

- 把 `_handle_detection_while_thinking`、`_try_fast_move_sync`、`_apply_board_change` 的判定逻辑拆到 `BoardSyncService`。
- 先让服务返回同步决策，再由 `ApplicationKernel` 提交状态变更。
- 不在同阶段修改视觉识别算法。

验收：

- `tests/test_board_tracker.py` 全绿。
- `tests/test_app.py` 中思考期间同步、pending move、低置信遮挡相关测试全绿。
- 服务不修改 UI 变量。

### 阶段 5：自动落子策略和点击适配器分离

- 抽出 `AutoPlayPolicy`。
- 把 Win32 点击移动到 `adapters/win32_input.py`。
- 内核只产出点击请求，不直接点击。

验收：

- 点击方式测试仍覆盖 single、double、hover_then_click 等模式。
- 自动落子 pending/确认/重试行为不变。

### 阶段 6：视觉和屏幕采集适配器化

- UI 不再直接调用 `ImageGrab`、`VisionEngine`、`detect_board`。
- `VisionAdapter` 返回统一 `DetectionSnapshot`。
- `ScreenCaptureAdapter` 负责屏幕区域和 DPI 细节。

验收：

- 视觉相关测试全绿。
- 屏幕框选、标定、持续检测 smoke 通过。

### 阶段 7：UI 最后接入

- `WuziqiDetectorApp` 改为纯 UI shell。
- UI 事件转命令，内核更新转渲染。
- 将 UI 代码迁移到 `wuziqi_detector/ui/`，`app.py` 保留启动入口。

验收：

- `app.py` 只保留 main、组合根、兼容导出。
- `test_app.py` 中业务测试已迁移到 application/services/domain。
- 手动 smoke 覆盖打开图片、框选、检测、推荐、自动落子、设置弹窗、标定。

## 测试策略

测试金字塔目标：

- `domain`：大量纯函数和 dataclass 测试，运行快。
- `services`：fake 端口测试推荐、毒手、自同步、自动落子策略。
- `application`：命令进、状态出、事件出，不需要 Tk。
- `adapters`：少量边界测试，fake 外部系统。
- `ui`：少量 smoke 和兼容测试。

迁移期间的规则：

- 每迁移一个旧方法，先保留旧方法签名作为包装器。
- 旧测试先不大改，等新服务测试覆盖稳定后，再移动测试位置。
- 高风险路径先补直接测试，再搬代码。
- 不用快照测试替代语义断言。核心流程要断言状态、事件、推荐结果和 pending move。

## 风险和缓解

| 风险 | 等级 | 缓解 |
|---|---|---|
| 内核设计过大，迟迟落不了地 | 高 | 阶段 1 只建边界和最小状态，不迁移复杂逻辑 |
| 行为漂移 | 高 | 旧方法保留薄包装；每阶段全量测试；失败回退 |
| 棋盘同步回归 | 高 | 阶段 4 单独执行；先补思考期间同步直接测试 |
| 推荐毒手逻辑回归 | 中高 | 阶段 3 先补直接测试；保留 fake engine 用例 |
| UI 与内核双状态不一致 | 中高 | 明确“业务状态以内核为真相”；UI 变量只做渲染缓存 |
| import/monkeypatch 大量断裂 | 中 | `app.py` 保留兼容导出；测试逐步迁移 |
| 适配器泄漏外部细节 | 中 | 端口接口只暴露领域类型；审查禁止 Tk/cv2/PIL/ctypes 泄漏进服务层 |

## 与现有 `docs/refactor-plan.md` 的关系

`docs/refactor-plan.md` 是拆分 `app.py` 的局部重构方案，可以作为迁移阶段的参考。本文档优先级更高，因为它定义的是长期架构边界。

两者的关系：

- `refactor-plan` 的 Win32、helper、推荐、同步、UI 拆分仍然有价值。
- 本文档要求这些拆分必须落到明确层级：domain、services、application、adapters、ui。
- 如果某一步只是把代码搬到新文件，但依赖方向仍然混乱，则不算完成解耦。

## 完成定义

长期完成状态：

- `app.py` 是薄入口和兼容导出，不再承载业务逻辑。
- UI 不直接调用引擎、视觉算法、Win32 点击和开局库文件。
- 推荐、棋盘同步、自动落子策略可在无 Tk 环境下完整测试。
- 核心应用流程可以通过 `ApplicationKernel.handle(command)` 驱动。
- 新功能有明确落点：领域规则进 domain，业务决策进 services，流程编排进 application，外部系统进 adapters，显示交互进 ui。
- 修改一个子系统时，测试失败范围能指向该子系统，而不是整片 `test_app.py` 同时震动。

