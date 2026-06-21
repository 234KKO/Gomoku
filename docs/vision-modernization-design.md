# 五子棋视觉层重构方案

## 1. 结论

当前项目不应继续把 OpenCV 规则检测作为核心视觉方案。OpenCV 仍然可以保留在截图、裁剪、透视变换、调试绘图等工程辅助层，但“棋盘是否存在、每个交点是什么棋子、画面是否被遮挡污染”这些关键判断应迁移到学习型视觉层。

推荐目标架构：

```text
屏幕截图
  -> 棋盘定位 BoardLocator
  -> 棋盘标准化 BoardNormalizer
  -> 225 点棋盘状态识别 BoardStateRecognizer
  -> 统一观测对象 BoardObservation
  -> 可信棋盘状态机 BoardTracker
  -> 引擎思考 / UI 展示 / 自动落子
```

长期目标不是“让 OpenCV 再准一点”，而是让视觉层能够输出置信度、未知状态和可回放样本，使程序知道“我看见了什么”和“我不确定什么”。

## 2. 当前问题判断

当前 OpenCV 方案的问题不只是阈值不准，而是技术假设太脆：

- 棋盘线网、棋子颜色、光照、皮肤、缩放、抗锯齿、动画都会影响规则阈值。
- 弹窗、棋手发言、鼠标遮挡会污染固定区域，规则检测很难区分“真实棋子”和“覆盖物”。
- 当前检测结果缺少置信度，状态机只能在“提交”和“拒绝”之间二选一。
- 后续如果要支持不同平台、不同棋盘皮肤、自动下棋、复盘、异常恢复，继续堆 OpenCV 规则会越来越难维护。

当前代码里已经有防污染思路，例如 `BoardTracker`、`UNKNOWN_STONE`、锁定棋盘采样、可信棋盘预览。这些是对的，应该保留。但视觉层需要变成一个更清晰的感知引擎。

## 3. 新架构原则

### 3.1 OpenCV 降级为工具层

OpenCV 可继续负责：

- 屏幕图像格式转换。
- 裁剪棋盘区域。
- 四角透视变换。
- 图像 resize / normalize。
- 绘制调试图、网格和识别结果。
- 在模型不可用时提供 legacy fallback。

OpenCV 不再作为最终棋子分类主逻辑。

### 3.2 模型输出必须带置信度

视觉层输出不应只是 `0/1/2/3`，而应包含：

- `stones`: 15x15，空/黑/白/未知。
- `confidence`: 15x15，每个点的最高类别置信度。
- `class_probs`: 可选，15x15x4。
- `unknown_mask`: 15x15。
- `board_quad`: 当前棋盘四角。
- `source_frame_id`: 帧编号。
- `debug`: 可选调试信息。

状态机根据置信度和连续帧稳定性决定是否提交。

### 3.3 状态机与视觉识别解耦

视觉层不负责判断“这步棋是否合法”。视觉层只回答“图像上像什么”。

`BoardTracker` 负责：

- 是否提交新棋盘。
- 是否冻结可信棋盘。
- 是否进入遮挡恢复确认。
- 是否允许补同步。
- 是否触发重新思考。

这样后续替换模型、换训练框架、换游戏平台时，不需要重写引擎和 UI 状态逻辑。

## 4. 推荐技术路线

### 4.1 BoardLocator：棋盘定位

第一阶段推荐保守实现：

```text
用户框选区域或点击四角
  -> 保存 board_quad
  -> 每帧按四角透视矫正
```

原因：

- 当前最急的是稳定识别棋盘状态，不是自动找棋盘。
- 手动四角标定能快速消除线网检测失败和区域偏移问题。
- 后续可以再加自动定位模型。

第二阶段升级：

```text
棋盘定位模型输出四角 / 分割 mask
  -> 自动更新 board_quad
  -> 低置信时回退到上一次可信 quad
```

可选模型形态：

- keypoint 模型：直接预测四个角点。
- segmentation 模型：预测棋盘区域 mask，再拟合四边形。
- object detection 模型：先框出棋盘，再做角点 refine。

### 4.2 BoardStateRecognizer：225 点状态识别

不建议把 YOLO 棋子检测作为第一选择。五子棋棋子只会出现在固定 225 个交点上，更适合格点状态识别。

推荐模型：

```text
输入：标准化棋盘图，例如 480x480 或 512x512
输出：15x15x4
类别：empty / black / white / unknown
```

也可以先做更容易训练的 patch classifier：

```text
输入：每个交点周围 48x48 patch
输出：empty / black / white / unknown
每帧运行 225 次或 batch 一次运行 225 个 patch
```

两种方案对比：

| 方案 | 优点 | 缺点 | 建议 |
| --- | --- | --- | --- |
| Patch classifier | 数据标注简单，容易调试，训练快 | 缺少全局棋盘上下文 | 第一阶段推荐 |
| Full-board 15x15 head | 一次推理输出全盘，能学习全局上下文 | 训练和标注复杂度更高 | 第二阶段升级 |
| YOLO 棋子检测 | 框架成熟，标注直观 | 需要框到点映射，固定格点优势没利用充分 | 可作为备用路线 |

### 4.3 BoardObservation：统一视觉输出协议

新增统一对象：

```python
@dataclass(frozen=True)
class BoardObservation:
    found: bool
    stones: np.ndarray | None
    confidence: np.ndarray | None
    unknown_mask: np.ndarray | None
    board_quad: np.ndarray | None
    frame_id: int
    source: str
    normalized_image: np.ndarray | None = None
    debug_image: np.ndarray | None = None
```

`app.py` 只消费 `BoardObservation`，不再直接依赖 OpenCV 检测结果细节。

### 4.4 DataRecorder：真实样本闭环

一步到位不是不采数据，而是数据采集要内置成系统能力，不做临时脚本。

必须记录：

- 每次视觉低置信帧。
- 每次 `BoardTracker` 拒绝提交的帧。
- 每次用户手动修正或重新框选后的帧。
- 每次程序棋盘与检测棋盘不一致的帧。
- 每次自动落子待确认失败的帧。

保存格式建议：

```text
data/vision_sessions/
  2026-06-10_001/
    frames/
      000001.png
      000002.png
    normalized/
      000001.png
      000002.png
    observations.jsonl
    tracker_events.jsonl
    labels.jsonl
```

样本不是为了“堆测试数据”，而是为了让视觉模型持续变强。

## 5. 关键接口设计

### 5.1 VisionEngine

```python
class VisionEngine:
    def observe(self, frame_bgr: np.ndarray) -> BoardObservation:
        ...
```

第一阶段实现：

```text
ManualQuadLocator + OpenCVBoardNormalizer + PatchStateRecognizer
```

第二阶段实现：

```text
ModelBoardLocator + OpenCVBoardNormalizer + ONNXBoardStateRecognizer
```

### 5.2 BoardLocator

```python
class BoardLocator:
    def locate(self, frame_bgr: np.ndarray) -> BoardLocation:
        ...
```

`BoardLocation`：

```python
@dataclass(frozen=True)
class BoardLocation:
    found: bool
    quad: np.ndarray | None
    confidence: float
    source: str
```

### 5.3 BoardNormalizer

```python
class BoardNormalizer:
    def normalize(self, frame_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
        ...
```

输出固定尺寸，例如 512x512。

### 5.4 BoardStateRecognizer

```python
class BoardStateRecognizer:
    def recognize(self, normalized_bgr: np.ndarray) -> BoardStatePrediction:
        ...
```

`BoardStatePrediction`：

```python
@dataclass(frozen=True)
class BoardStatePrediction:
    stones: np.ndarray
    confidence: np.ndarray
    class_probs: np.ndarray | None
    unknown_mask: np.ndarray
    source: str
```

## 6. 训练数据策略

### 6.1 第一批数据

先采集 300 到 1000 张真实截图，覆盖：

- 空棋盘。
- 开局、中盘、终局。
- 黑棋多、白棋多、棋子密集。
- 不同缩放比例。
- 弹窗遮挡。
- 棋手发言遮挡。
- 鼠标指针遮挡。
- 高亮最后一步。
- 推荐点标记或平台 UI 动画。

### 6.2 标注方式

第一阶段不建议标注检测框。推荐标注 15x15 状态矩阵：

```json
{
  "frame": "frames/000123.png",
  "quad": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
  "stones": [
    "000000000000000",
    "000000000000000",
    "...",
    "000000010000000"
  ],
  "unknown": [
    "000000000000000",
    "..."
  ]
}
```

类别编码：

```text
0 = empty
1 = black
2 = white
3 = unknown / occluded
```

### 6.3 自动预标注

可以利用当前 OpenCV 检测做弱预标注，但必须允许人工修正。

流程：

```text
OpenCV legacy 检测
  -> 生成初始 stones
  -> 人工快速修正
  -> 进入训练集
```

这样不是继续依赖 OpenCV，而是把它用作标注加速器。

## 7. 推理部署

推荐部署格式：

```text
PyTorch 训练
  -> 导出 ONNX
  -> ONNX Runtime 推理
```

原因：

- 主程序仍是 Python 桌面程序。
- ONNX Runtime 部署稳定，CPU 可跑，后续可切 GPU。
- 模型文件可以和程序逻辑分离，方便替换版本。

目录建议：

```text
models/
  vision/
    board_state_patch_v1.onnx
    board_state_full_v2.onnx
    metadata.json
```

`metadata.json` 示例：

```json
{
  "name": "board_state_patch_v1",
  "input_size": [48, 48],
  "classes": ["empty", "black", "white", "unknown"],
  "normalization": "imagenet",
  "confidence_threshold": 0.82
}
```

## 8. 与现有代码的迁移关系

保留：

- `wuziqi_detector/game_logic.py`
- `wuziqi_detector/engine.py`
- `wuziqi_detector/board_tracker.py`
- `wuziqi_detector/board_render.py`
- 大部分 UI 和引擎思考逻辑

重构：

- `wuziqi_detector/detector.py` 降级为 legacy adapter。
- `app.py` 改为消费 `VisionEngine.observe()`。
- `BoardTracker.observe()` 改为消费 `BoardObservation` 或带置信度的棋盘。

新增：

```text
wuziqi_detector/vision/
  __init__.py
  observation.py
  locator.py
  normalizer.py
  recognizer.py
  engine.py
  recorder.py
  legacy.py
```

## 9. 风险与防护

### 9.1 模型误判比漏检更危险

模型高置信误判会污染可信棋盘。防护：

- 设置 `unknown` 类。
- 低置信点不提交。
- 新增棋子必须连续帧稳定。
- 状态机继续检查棋序合法性。
- 对新增多子变化设置更高确认门槛。

### 9.2 训练数据覆盖不足

第一版模型可能只适配当前平台和皮肤。防护：

- 内置样本记录器。
- 每次拒绝同步都能保存样本。
- 模型版本化。
- 保留 legacy fallback 和手动修正入口。

### 9.3 一次性重构过大

防护：

- 先定义接口和 adapter，让旧 OpenCV 检测也能输出 `BoardObservation`。
- UI 先只替换数据入口，不同时重写引擎逻辑。
- 每个阶段都有可运行程序。

## 10. 阶段路线

### 阶段 0：接口统一

目标：不改变识别效果，只把现有 OpenCV 检测包成 `BoardObservation`。

验收：

- 旧检测路径仍能运行。
- UI 和 `BoardTracker` 使用统一观测对象。
- 测试覆盖 `UNKNOWN`、置信度缺失、legacy fallback。

### 阶段 1：手动四角标定 + 透视标准化

目标：先解决棋盘几何不稳定。

验收：

- 用户可以保存棋盘四角。
- 每帧输出标准化棋盘图。
- 棋盘区域轻微偏移时不需要重新霍夫检测。

### 阶段 2：数据记录器

目标：开始积累真实失败样本。

验收：

- 低置信、遮挡拒绝、同步异常自动保存。
- 每条样本包含 frame、normalized image、observation、tracker event。
- 可用脚本导出训练清单。

### 阶段 3：Patch 分类模型

目标：用模型替换 225 点颜色规则。

验收：

- ONNX 模型可加载。
- 每帧输出 15x15 stones/confidence/unknown。
- 在录制样本上比 legacy OpenCV 少漏同步、少误提交。

### 阶段 4：状态机置信度升级

目标：让 `BoardTracker` 使用置信度和 unknown mask。

验收：

- 低置信新增棋子不会直接提交。
- 高置信合法新增棋子能提交。
- 遮挡恢复需要连续确认。
- 我方待确认落子有专门恢复路径。

### 阶段 5：自动棋盘定位模型

目标：减少手动框选依赖。

验收：

- 模型可自动定位棋盘。
- 定位低置信时回退手动 quad。
- 棋盘移动后能恢复。

## 11. 预期收益

相对当前 OpenCV 方案，长期收益：

- 更能适配不同棋盘皮肤和显示环境。
- 遮挡和发言污染能输出 unknown，而不是误判成棋子。
- 视觉层可量化评估，不再靠感觉调阈值。
- 后续自动落子、复盘、平台迁移都基于同一个观测协议。
- 程序状态机可以更稳地处理漏帧、补同步和思考取消。

短期代价：

- 需要引入模型训练和 ONNX 推理。
- 需要做数据记录和标注工具。
- 第一版模型需要真实样本迭代。

整体判断：如果目标只是临时能用，继续修 OpenCV 更快；如果目标是长期可靠并支持后续功能，应以视觉模型为主线重构。

## 12. Current implementation status

- Phase 1 is the default runtime path when `data/vision/board_quad.json` exists: the app warps the saved quad to a normalized board and samples the 15x15 state with calibrated rules.
- Phase 3 remains opt-in. Set `WUZIQI_USE_ONNX_VISION=1` to try `models/vision/board_state_patch_v1.onnx`; failures fall back to calibrated rules before legacy OpenCV.
- Phase 2 data capture is available with `WUZIQI_RECORD_VISION=1`. The app records only difficult observations (`not_found`, `unknown_points`, `low_confidence`) into `data/vision_sessions/`.
- Export recorded sessions with `python -m wuziqi_detector.vision.dataset_export --root data\vision_sessions --output data\vision\training_manifest.jsonl`.
