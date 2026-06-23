# 视觉检测旧标定导致边缘棋子误判

## 现象

在检测 `img/image copy.png` 后，结果图 `img/image.png` 的右侧可信棋盘出现大量黑棋，集中在右边缘列和底部边缘行。

肉眼看原始棋盘时，实际只有 2 个黑子、2 个白子，以及一个橙色圆环提示点；右侧密集黑棋不是正常识别结果。

## 根因

这次不是棋盘渲染本身在乱画，而是视觉后端提交了错误棋盘状态。

应用默认创建 `VisionEngine()`。当 `data/vision/board_quad.json` 存在时，默认后端会使用 `CalibratedRuleVision`。这份保存的四点标定来自旧画面，尺寸和当前输入图不匹配：

```text
当前图像尺寸: 669x675
检测到的网格角点:
[[ 34.5  28. ]
 [636.5  28. ]
 [636.5 630.5]
 [ 34.5 630.5]]

保存的旧 quad:
[[ 29.  23.]
 [766.  23.]
 [772. 763.]
 [ 34. 760.]]

最大角点偏差: 约 190px
```

旧逻辑在保存的 quad 不匹配当前网格时，仍然拿这个旧 quad 做透视标准化采样。由于 quad 超出了当前图片边界，`cv2.warpPerspective` 会把越界区域填成黑色，采样器随后把这些黑边当成大量黑棋，于是右侧可信棋盘出现边缘黑棋洪泛。

## 和重构的关系

这次问题和重构有关，但不是“重构把棋子算法改坏了”。

更准确地说：重构后默认视觉路径更依赖 `VisionEngine -> CalibratedRuleVision`，而旧的全局标定文件 `data/vision/board_quad.json` 仍然会自动参与新流程。`open_image()` 会重置 `locked_board_detection`、`board_tracker`、`move_history`，但不会删除或忽略保存的旧 quad。于是旧状态泄漏进新视觉管线，导致新输入图被旧标定误采样。

判断这类问题时，不要只看最终右侧棋盘。要把链路拆开看：

1. 原始输入图是什么。
2. `detect_board(image)` 的棋子计数是什么。
3. `VisionEngine().observe(image)` 的后端和 `method` 是什么。
4. 保存的 quad 是否在当前图像边界内。
5. `board_tracker.committed_board` 是否已经提交了错误状态。

## 这次修复

修复在 `wuziqi_detector/vision/calibrated_rule.py`：

- 如果保存的 quad 和当前检测到的网格匹配，继续使用保存标定。
- 如果保存的 quad 已经超出当前 frame，且 OpenCV 已经检测到完整 15x15 网格，则回退使用当前图像检测到的网格结果。
- 抽出 `_quad_fits_frame()`，专门判断保存标定是否适用于当前输入图。
- 抽出 `_quad_from_grid_result()` 和 `_observation_from_grid_result()`，避免重复组装观察结果。

另外还修了两个相邻问题：

- `wuziqi_detector/board_render.py` 的右侧棋盘底色按 OpenCV BGR 通道写反，导致暖色棋盘显示成偏蓝。
- 白子阈值过宽，亮色阴影/高光可能被误判为白子，已收紧 `detector.py` 和 `calibrated_rule.py` 的白子判定。

## 验证命令

快速验证当前原图：

```powershell
@'
import cv2
import numpy as np
from wuziqi_detector.vision.engine import VisionEngine

image = cv2.imread(r"D:\Users\28717\Desktop\tool\wuziqi\img\image copy.png")
obs = VisionEngine().observe(image)
print("method", obs.method)
print("black", int((obs.stones == 1).sum()), np.argwhere(obs.stones == 1).tolist())
print("white", int((obs.stones == 2).sum()), np.argwhere(obs.stones == 2).tolist())
'@ | python -
```

期望结果：

```text
method calibrated_rule_opencv_grid
black 2 [[7, 7], [7, 8]]
white 2 [[6, 8], [7, 9]]
```

完整回归：

```powershell
python -m pytest -q --basetemp pytest_tmp -p no:cacheprovider
```

## 下次排查清单

遇到“右侧棋盘突然出现一大片边缘棋子”时，按这个顺序查：

1. 先确认拿来检测的是原始棋盘图，不是左右拼接后的结果图。
2. 跑 `detect_board(image)`，看 legacy 检测是否已经出错。
3. 跑 `VisionEngine().observe(image)`，看默认后端和 `method`。
4. 打印 `data/vision/board_quad.json`，和当前图检测角点比较。
5. 如果 quad 超出当前图像边界，优先怀疑旧标定污染。
6. 如果视觉输出正常但右侧仍异常，再查 `board_tracker.committed_board` 和 `previous_board`。

## 测试是否应该保留

这次新增的回归测试建议保留。

它们不是一次性测试，而是在锁住三个真实故障：

- 保存的旧 quad 超出当前图片时，不应产生边缘黑棋洪泛。
- 高光/阴影不应被识别成大量白子。
- 右侧可信棋盘底色不应因 BGR/RGB 写反变成偏蓝。

重构完成后，可以清理重复的、只验证旧兼容层的测试，但不要删除这些针对真实缺陷的回归测试。更好的做法是：把重复覆盖从 `tests/test_app.py` 逐步迁移到服务层/视觉层测试，而不是把缺陷回归测试删掉。
