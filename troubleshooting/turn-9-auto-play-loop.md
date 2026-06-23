# 第九回合白棋循环思考

## 现象

在第九个回合左右，轮到我方白棋时，界面会反复停在约 `0.2s` 的思考状态，看起来像“无限循环思考”。

日志里常见这种形态：

```text
auto_play_sync tracker stage=update thinking=False pending_move=(11, 3) recommended_move=(11, 3) accepted=False reason=mixed_add_remove relock=True
ignored obstructed board observation kind=undo_detected reason=mixed_add_remove relock=True
```

## 根因

这次不是引擎真的卡住了，而是视觉同步链路反复把当前画面判成“遮挡/悔棋异常”。

关键点有两个：

1. `VisionEngine -> CalibratedRuleVision` 仍然会吃到旧的 `data/vision/board_quad.json`。
2. 在某些实时截图里，旧 quad 还在当前 frame 边界内，所以不会触发“越界回退”，而是继续按旧 quad 做透视采样。

一旦这个旧 quad 采样出来的棋盘接近整盘同色洪泛，`BoardTracker` 就会把它当成 `mixed_add_remove`，`pending_move` 一直无法释放，自动落子/重试就会反复触发，于是看起来像循环思考。

## 解决

修复放在 `wuziqi_detector/vision/calibrated_rule.py`：

- 如果旧 quad 归一化结果出现明显单色洪泛，而当前帧里 OpenCV 网格结果正常，就改用当前可见网格。
- 锁定网格读取时，只在“占用点很多且几乎全是同一种颜色”的情况下才判定为洪泛并丢弃。

这能挡住“整盘黑子”的假洪泛，也不会误杀正常早盘里的单个黑子或少量混色。

## 保留的测试

这类测试应该保留，因为它们在守真实回归：

- 旧 quad 在 frame 内但读成洪泛时，应切到当前可见网格。
- 锁定网格读成全黑/全白洪泛时，应丢弃。
- 单个黑子或少量混色，不应被误判成洪泛。

## 结论

这不是“重构把旧代码完全写坏了”，更像是：重构后同步链路变清晰了，把旧标定残留暴露出来了。

以后看到“第九回合白棋反复思考”，优先查：

1. 当前帧是不是还在吃旧 quad。
2. `pending_move` 有没有一直没释放。
3. 日志里是不是持续出现 `mixed_add_remove`。
