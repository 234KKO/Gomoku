# SKILL: Vision Board Sync Debugger

> 五子棋视觉系统两侧棋盘不一致 / 引擎卡在"等待画面恢复确认"的诊断与修复技能

---

## Trigger

当用户报告以下任一现象时，立即激活此技能：

1. 左侧原始棋盘检测到了新棋子，但右侧简化棋盘（蓝色背景）未显示
2. 右侧简化棋盘出现红色方框标记，但程序不触发思考
3. 状态栏显示 **"思考：等待画面恢复确认"** 且长时间不恢复
4. 对方（尤其是白子）落子后，引擎冻结不思考
5. 用户明确说"棋盘不一致"或"不思考"与视觉同步相关

---

## Context

本项目的五子棋视觉系统有两条检测路径：

| 路径 | 触发条件 | 核心代码 |
|---|---|---|
| **Locked Grid** | 近期成功检测到完整 15×15 网格 | `detector.py::_classify_stone()` |
| **Fallback** | 网格丢失或校验失败 | `calibrated_rule.py::GridRuleSampler.sample()` |

两条路径的遮挡检测优先级曾经不一致（bug 根源）：
- Fallback 先检查遮挡物 → 再检查黑白子
- Locked Grid 先检查黑白子 → 再检查遮挡物

---

## Root Cause Chain

```
对方落子 → 光标/动画覆盖在棋子上 → 产生鲜艳像素
    ↓
vivid_ratio > 0.18 触发遮挡检测
    ↓
Fallback 路径的 to_stone() 返回 UNKNOWN
    ↓
BoardTracker._merge_unknown() 用 committed_board 旧值填充
    ↓
新棋子被"吞掉"，trusted board 仍为 EMPTY
    ↓
tracker 发现 diff 不合法 → state = OCCLUDED
    ↓
引擎冻结，显示"等待画面恢复确认"
```

---

## Steps

### Step 1: 确认视觉路径

查看日志或询问用户，当前使用的是哪条路径：

```python
# 日志搜索关键词
"method=calibrated_rule_locked_grid"  # Locked Grid 路径
"method=calibrated_rule"              # Fallback 路径
```

### Step 2: 应用修复（四项必须同时执行）

#### 2.1 翻转判定优先级

文件: `wuziqi_detector/vision/calibrated_rule.py`

方法: `CellEvidence.to_stone()`

**错误顺序**（旧代码）：
```python
if self.vivid_ratio > 0.18 and self.vivid_core_ratio >= 0.08:
    return UNKNOWN, np.float32(0.0)       # 遮挡物优先
if self.dark_ratio > 0.42 and self.mean_value < 125.0:
    return BLACK, np.float32(confidence)
```

**正确顺序**：
```python
# 1. 优先判定黑白子
if self.dark_ratio > 0.42 and self.mean_value < 125.0:
    confidence = min(0.99, 0.70 + float(self.dark_ratio) * 0.35)
    return BLACK, np.float32(confidence)
if self.bright_ratio > 0.34 and self.dark_ratio < 0.35 and self.mean_value > 170.0:
    confidence = min(0.99, 0.70 + float(self.bright_ratio) * 0.35)
    return WHITE, np.float32(confidence)

# 2. 黑白子特征不明显时，才判为遮挡物
if self.vivid_ratio > 0.18 and self.vivid_core_ratio >= 0.08:
    return UNKNOWN, np.float32(0.0)
if self.edge_ratio > 0.45:
    return UNKNOWN, np.float32(0.0)
return EMPTY, np.float32(0.90)
```

#### 2.2 放宽白子阈值

透视归一化后白子可能变暗。同一文件中：

```python
# Before
self.bright_ratio > 0.34 and self.dark_ratio < 0.35 and self.mean_value > 170.0
confidence = min(0.99, 0.70 + float(self.bright_ratio) * 0.35)

# After
self.bright_ratio > 0.26 and self.dark_ratio < 0.40 and self.mean_value > 160.0
confidence = min(0.99, 0.65 + float(self.bright_ratio) * 0.35)
```

#### 2.3 同步 Locked Grid 路径

文件: `wuziqi_detector/detector.py`

方法: `_classify_stone()`

```python
# Before
if bright_ratio > 0.34 and dark_ratio < 0.35 and mean_value > 170:
    return 2  # WHITE

# After
if bright_ratio > 0.26 and dark_ratio < 0.40 and mean_value > 160:
    return 2  # WHITE
```

#### 2.4 消除级联拒绝

文件: `wuziqi_detector/board_tracker.py`

常量: `NEARBY_UNTRUSTED_RADIUS`

```python
# Before
NEARBY_UNTRUSTED_RADIUS = 1

# After
NEARBY_UNTRUSTED_RADIUS = 0
```

### Step 3: 验证修复

指导用户执行：

1. 启动程序 → 框选棋盘区域 → 标定四角
2. 让对方（尤其是白子）落子
3. 观察右侧简化棋盘是否**立即同步**显示新棋子
4. 观察是否**不画红框**
5. 观察引擎状态是否从"等待画面恢复确认"变为**正常思考**

如果仍有问题，进入 Step 4。

### Step 4: 深度诊断（修复未生效时）

#### 4.1 查看日志关键词

| 关键词 | 含义 | 修复方向 |
|---|---|---|
| `reason=unexpected_color` | 新增棋子颜色违反回合顺序 | Step 2.1 + 2.2 |
| `reason=nearby_low_confidence` | 邻域 UNKNOWN 触发级联拒绝 | Step 2.4 |
| `reason=board_changed_many` | 多位置同时变化 | 检查 `is_legal_catchup_change` |
| `method=calibrated_rule_locked_grid` | 使用 Locked Grid 路径 | Step 2.3 |
| `method=calibrated_rule` | 使用 Fallback 路径 | Step 2.1 + 2.2 |

#### 4.2 提取实际像素值

在 `CellEvidence.to_stone()` 中临时添加日志：

```python
print(f"[{row},{col}] dark={self.dark_ratio:.2f} bright={self.bright_ratio:.2f} mean={self.mean_value:.1f} vivid={self.vivid_ratio:.2f} vivid_core={self.vivid_core_ratio:.2f} edge={self.edge_ratio:.2f}")
```

运行后拿到实际值，对比阈值判断哪个条件未满足。

#### 4.3 检查 `_is_single_color_flood`

如果 Locked Grid 被意外清除，检查：

文件: `wuziqi_detector/vision/calibrated_rule.py`

方法: `_is_single_color_flood()`

当前逻辑过于激进，可增加容忍：

```python
def _is_single_color_flood(self, stones: np.ndarray) -> bool:
    non_empty = stones[stones != EMPTY]
    if non_empty.size == 0:
        return False
    if non_empty.size <= 3:  # 少于 3 颗棋子的单种颜色不是 flood
        return False
    return bool(np.all(non_empty == non_empty[0]))
```

---

## Key Code Locations

| 文件 | 函数 | 作用 |
|---|---|---|
| `wuziqi_detector/vision/calibrated_rule.py:28-46` | `CellEvidence.to_stone()` | Fallback 路径石子分类 |
| `wuziqi_detector/vision/calibrated_rule.py:57-87` | `GridRuleSampler.sample()` | 归一化图像采样 |
| `wuziqi_detector/detector.py:165-178` | `_classify_stone()` | Locked Grid 路径分类 |
| `wuziqi_detector/detector.py:181-206` | `_has_colored_obstruction()` | Locked Grid 遮挡检查 |
| `wuziqi_detector/board_tracker.py:65-230` | `BoardTracker.observe()` | 追踪器主流程 |
| `wuziqi_detector/board_tracker.py:252-261` | `_merge_unknown()` | UNKNOWN 合并到旧值 |
| `wuziqi_detector/board_tracker.py:305-324` | `_nearby_untrusted_rejection_reason()` | 邻域级联拒绝 |
| `wuziqi_detector/board_render.py:46-57` | `render_trusted_board()` | 右侧蓝板渲染（红框条件） |
| `app.py:823-840` | `_build_result_preview()` | 左右面板合成 |

---

## Examples

### Example 1: 白子被吞

**输入**: 用户说对方下了白子，左侧有紫圈，右侧没有白子也没有红框
**诊断**: `observation` 中该位置为 `UNKNOWN` → `_merge_unknown` 替换为 EMPTY → 右侧不显示且不画红框（因为 `observation == UNKNOWN` 不满足红框条件）
**修复**: Step 2.1（优先级翻转）+ Step 2.2（放宽白子阈值）

### Example 2: 黑子有红框但引擎不思考

**输入**: 用户说右下角黑子位置有红框，状态是"等待画面恢复确认"
**诊断**: 黑子被检测到（不是 UNKNOWN），但 tracker 整体拒绝了变化。可能是 `_nearby_untrusted_rejection_reason` 因为附近白子被标为 UNKNOWN 而触发级联拒绝
**修复**: Step 2.4（消除级联拒绝）

### Example 3: 两条路径结果不一致

**输入**: 有时能同步，有时不能
**诊断**: 程序在 `locked_grid` 和 `fallback` 之间来回切换，两条路径的阈值/优先级不同
**修复**: Step 2.1 + Step 2.3（确保两条路径一致）

---

## Related Memories

- [[vision-board-sync-debug]] — 本次修复的项目记忆（提交历史、分支名、变更摘要）
