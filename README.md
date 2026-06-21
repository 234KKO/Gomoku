# 五子棋棋盘检测程序

这是一个基于 OpenCV 的本地桌面程序，用来检测五子棋棋盘图片中的 15x15 线网，并识别黑棋、白棋位置。

## 运行

```powershell
pip install -r requirements.txt
python app.py
```

打开程序后选择一张棋盘图片，点击“开始检测”即可。

也可以点击“框选屏幕区域”，用鼠标框住屏幕上的棋盘。框选完成后程序会保存该屏幕区域，并自动持续截图、检测、刷新结果。点击“停止持续检测”可以结束循环。

## 半自动对战

点击“选择引擎”可以选择 Rapfi 或其他支持 Gomocup/Piskvork 协议的五子棋引擎程序。框选棋盘后，程序会持续观察棋盘：

1. 检测棋盘和棋子位置
2. 对比上一帧棋盘
3. 根据“我方颜色”判断对方新增落子
4. 在界面中显示推荐坐标，并在棋盘图上用蓝色标记

“我方颜色”支持：

- `white`：我方后手白棋，程序检测到新增黑棋后推荐白棋落点
- `black`：我方先手黑棋，程序检测到新增白棋后推荐黑棋落点

如果没有选择引擎，程序会使用内置保底策略：优先成五，其次堵对方成五，再选择中心附近空位。

## 算法流程

1. 灰度化与直方图均衡化
2. 高斯滤波
3. Canny 边缘检测
4. 概率霍夫直线检测
5. 将接近水平和垂直的线分别聚类
6. 筛选出规则的 15 条横线和 15 条竖线
7. 计算并绘制 15x15 个交点
8. 在每个交点附近取圆形区域，按亮暗比例识别黑棋、白棋或空位

## 视觉层路线

当前程序保留 OpenCV legacy 检测路径，同时引入 `wuziqi_detector.vision` 统一视觉接口。后续视觉模型会输出 15x15 棋盘状态、置信度和 unknown 点，主程序通过可信棋盘状态机决定是否提交。

## 棋子识别

检测成功后，界面会显示黑棋和白棋数量。日志文件会记录棋子坐标：

```text
logs/wuziqi_detector.log
```

棋子坐标使用 `(row, col)`，即第几行、第几列，范围是 `0` 到 `14`。

## 适用图片

当前版本适合棋盘占画面较大、光照相对均匀、棋盘线接近水平/垂直的图片。如果图片透视变形很强，后续可以加入棋盘四角定位和透视矫正。

## 测试

```powershell
python -m pytest -q
```

## ONNX patch model

At startup the app automatically looks for:

```text
models/vision/board_state_patch_v1.onnx
data/vision/board_quad.json
```

If `data/vision/board_quad.json` exists, the app uses the calibrated rule backend by default. The ONNX patch backend is opt-in: set `WUZIQI_USE_ONNX_VISION=1` before starting the app. If ONNX is enabled but the model cannot be loaded, the app falls back to calibrated rules, then to the legacy OpenCV backend. Before using either calibrated backend, select the board region and use "标定棋盘四角" to save `data/vision/board_quad.json`.

The ONNX backend is experimental and opt-in. The recommended default path for the current stable desktop workflow is calibrated rule vision from a saved board quad, with legacy OpenCV as fallback. State synchronization, obstruction handling, and auto-play safety are backend-agnostic and consume the unified board observation output.

The current ONNX wrapper expects `float32 [225, 48, 48, 3]` BGR patches in `0-1`, and model output `[225, 4]` with classes `empty / black / white / unknown`.
## Minimal patch-model training

A first `board_state_patch_v1.onnx` can be generated from the current smoke images with weak labels from the legacy detector:

```powershell
python -m wuziqi_detector.vision.train_patch_model --image-dir data\vision\smoke --quad data\vision\board_quad.json --output-dir models\vision
python -m wuziqi_detector.vision.smoke_onnx --image data\vision\smoke\image.png --output-dir data\vision\smoke\onnx_check
```

This writes:

```text
models/vision/board_state_patch_v1.onnx
models/vision/metadata.json
models/vision/training_report.json
```

The first model is only a closed-loop artifact unless the training report has enough examples for every class. If `white` or `black` has very few samples, the model is expected to output many `unknown` points. Collect more real screenshots and correct weak labels before trusting ONNX for automatic play.

## Vision data collection

Set `WUZIQI_RECORD_VISION=1` before starting the app to passively save difficult frames under `data/vision_sessions/`. The recorder captures only `not_found`, `unknown_points`, and `low_confidence` observations, including the raw frame, normalized board image, stones, confidence, unknown mask, and board quad.

Export collected sessions into a review/training manifest:

```powershell
python -m wuziqi_detector.vision.dataset_export --root data\vision_sessions --output data\vision\training_manifest.jsonl
```

The manifest keeps `image` and `stones` fields for training, plus `frame`, `event`, `confidence`, `unknown_mask`, and `board_quad` for manual review. Add `--include-unlabeled` to also export `not_found` frames without stones.
