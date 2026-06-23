# 设计：棋子颜色判定改为「相对棋盘底色」(解决青绿/木纹底色误判)

日期：2026-06-22
状态：待用户评审

## 1. 背景与问题

多个平台的棋盘底色不同(青绿、木纹、深色)。当前 9234e57 的棋子分类用**绝对灰度阈值**：

- `calibrated_rule.py::CellEvidence.to_stone()`：`dark_ratio>0.42 且 mean<125 → 黑`
- `detector.py::_classify_stone()`：同类绝对阈值

青绿棋盘实测全局灰度 mean≈204、底色 gray≈223。底色灰度本身落进或接近「暗→黑子」的区间，导致**空棋盘被大面积判成黑子**（用户实测现象）。这是绝对阈值不适配不同底色的必然结果。

## 2. 目标与非目标

### 目标
- 让棋子判定不依赖底色绝对亮度，青绿/木纹/浅色底都能正确区分 空 / 黑 / 白。

### 非目标（明确不做，避免重蹈上次 rework 覆辙）
- **不碰定位**：保持现有「框选矩形 → 均分 15×15」与 quad 透视，不引入 grid_model 自动拟合。
- **不碰 BoardTracker**：不加任何硬拦截（不引入 board_safety / impossible_stone_counts）。
- **不引入新管线**：不新增 point_classifier.py / grid_model.py。
- 不做模型训练、不喂图。
- 不提交 git（用户要求，便于回退）。

## 3. 核心方法：相对棋盘底色的填充比例

对每个交点的取样 patch（半径 = 格距 × 0.34，与现状一致）：

1. 先算**棋盘底色参照** `board_ref` = 归一化图整盘灰度中位数（青绿实测 223，木纹约 176）。底色占绝大多数面积，中位数稳定代表底色。
2. 对 patch 内圆盘区域：
   - `dark_fill` = 灰度 < `board_ref - DARK_MARGIN` 的像素比例（明显比底色暗）
   - `bright_fill` = 灰度 > `board_ref + BRIGHT_MARGIN` 的像素比例（明显比底色亮）
3. 判定：
   - `dark_fill ≥ DARK_FILL_T` → BLACK
   - `bright_fill ≥ BRIGHT_FILL_T` → WHITE
   - 否则维持现有 vivid/edge 遮挡判定 → UNKNOWN，再否则 → EMPTY

因为比较的是「patch 相对它所在棋盘的底色」，底色是什么颜色都被自动抵消 —— 这是治本点。

### 真帧实测（img/1.png，青绿棋盘，board_ref=223）

| 类型 | dark_fill | bright_fill |
|---|---|---|
| 黑子 | 0.98 | 0.00 |
| 白子 | 0.01 | 0.83 |
| 星位小点 | 0.40 | 0.00 |
| 空点（含十字线） | 0.15–0.24 | 0.00 |

黑子(0.98) 与 空点/星位(≤0.40) 清晰分离；白子(0.83) 与其它(0) 清晰分离。

## 4. 阈值确定策略（关键，吸取上次教训）

**不在设计里拍死阈值数字。** 阈值必须同时满足两组证据，用测试套件做硬门槛：

1. 真帧 img/1.png：黑子→BLACK、白子→WHITE、空点/星位→EMPTY。
2. 现有合成测试 patch（木纹/绿底，棋子半径较小，实测黑子 dark_fill≈0.52）。

已知难点：真帧星位 dark_fill=0.40 与合成黑子 0.52 窗口窄。处理方式（实现阶段择优）：
- 优先：选取能同时分开两组的 `DARK_FILL_T`（约 0.45–0.50 之间验证）。
- 若星位仍会误判：加一个轻量二级判据 —— 棋子是**实心圆盘**（暗像素连通、居中、占满 core 区），星位是**细十字 + 小点**（暗像素沿线分布、core 占比低）。即额外要求 core 区(半径 0.42)暗填充也高。

初始占位常量（实现起点，最终以测试为准）：
```
DARK_MARGIN   = 60
BRIGHT_MARGIN = 12
DARK_FILL_T   = 0.50
BRIGHT_FILL_T = 0.40
```

## 5. 改动范围（精确到函数）

两条分类路径都要改成同一套相对逻辑（历史 bug 正是两处口径不一致）：

1. **`wuziqi_detector/vision/calibrated_rule.py`**
   - `GridRuleSampler.sample()`：计算并下传 `board_ref`（整盘灰度中位数）。
   - `_cell_evidence()`：新增 `dark_fill` / `bright_fill`（相对 `board_ref`），存入 `CellEvidence`。
   - `CellEvidence.to_stone()`：黑白子判定改用 `dark_fill` / `bright_fill`；vivid/edge/UNKNOWN/EMPTY 分支保留。
2. **`wuziqi_detector/detector.py`**
   - `_classify_stone()`：同样改为相对 `board_ref` 的填充比例判定，口径与上面一致。
   - 该路径的 board_ref 取样窗口需能拿到棋盘底色（用整盘或大范围中位数）。

**不改**：observe() 的路径切换、BoardTracker、app.py、定位、UI。

## 6. 数据流（不变）

```
框选矩形 → quad 透视归一化 → 逐交点取 patch
  → [改这里] 相对 board_ref 的 dark_fill/bright_fill 判定 → 空/黑/白/UNKNOWN
  → BoardObservation → BoardTracker(原样) → 推荐/落子
```

## 7. 测试与验证

- 新增单元测试：合成 青绿底/木纹底/深色底 的 空/黑/白 patch，断言分类正确（覆盖多底色，证明 brightness-invariant）。
- 新增真帧测试：把 img/1.png 作为小 fixture（或在测试里按已知交点坐标取样），断言两黑一白被正确识别、其余为空、星位不误判。
- 现有全部测试必须继续通过（证明没碰坏 9234e57 与其它平台）。
- 验证门槛：上述测试全绿，才算完成；否则继续调阈值/加二级判据。

## 8. 风险与回退

- 风险：星位/十字线与黑子的 fill 窗口窄 → 用 core 区二级判据兜底；真帧+合成测试双重把关。
- 风险：某平台棋子是半透明/带高光 → 后续如出现，再按同样「拿真帧量数值」的方式扩展，不预先过度设计。
- 回退：全程不提交 git，改动留工作区；`git checkout -- <file>` 即可单文件回退，或整体丢弃回到 9234e57。
- 之前的 rework 仍安全存在 `stash@{0}`，本方案与它无关、不依赖它。
