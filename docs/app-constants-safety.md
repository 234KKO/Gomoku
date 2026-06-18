# app.py 常量误删问题复盘与加固

## 问题

删除 UI 控件（标定棋盘四角按钮）时，连带删除了同文件中靠前位置的 5 个引擎常量，导致毒检查（poison check）逻辑因 `NameError` 被打断，引擎返回未经验证的"有毒"着法。

被误删的常量：

```python
MAX_POISON_CHECK_CANDIDATES = 3
MAX_EXPANDED_POISON_CHECK_CANDIDATES = 28
MIN_POISON_CHECK_TIMEOUT_MS = 1000
SELF_CHECK_TIMEOUT_MS = 7000
POISON_CHECK_RESERVE_MS = SELF_CHECK_TIMEOUT_MS + POISON_CHECK_TIMEOUT_MS * 2 + 1000
```

## 根因链

1. 常量与 UI 类混放在同一个文件，删除 UI 代码时扩散到了不相关的模块常量
2. `except Exception` 在 `_compute_recommendation` 中吞掉了 `NameError`，没有暴露代码缺陷
3. 测试未覆盖"常量存在且可用"这一最基本的回归点

## 加固方案

### 1. 常量区隔离（最小改动）

在 `app.py` 中把模块常量按职责分为两段，中间以注释分隔。视觉隔离即可降低误删概率，不引入新文件或导入链。

```python
# === 引擎 / 游戏逻辑常量（与 UI 无关，删除 UI 代码时请勿动）===
MAX_POISON_CHECK_CANDIDATES = 3
MAX_EXPANDED_POISON_CHECK_CANDIDATES = 28
MIN_POISON_CHECK_TIMEOUT_MS = 1000
SELF_CHECK_TIMEOUT_MS = 7000
POISON_CHECK_RESERVE_MS = SELF_CHECK_TIMEOUT_MS + POISON_CHECK_TIMEOUT_MS * 2 + 1000
TOTAL_THINK_BUDGET_MS = 20000
ENGINE_THINK_TIMEOUT_MS = 17000
MATCH_BUDGET_MS = 900000
# ================================================================

# === UI / 棋盘相关常量 ===
STABLE_THINKING_CHANGE_FRAMES = 2
STABLE_BOARD_MOVE_FRAMES = 2
LEGAL_MOVE_NEIGHBOR_RADIUS = 4
VISION_LOW_CONFIDENCE_THRESHOLD = 0.55
# ==========================
```

### 2. 启动时 sanity check（防御性编程）

在应用初始化时校验引擎常量是否存在且语义合理，可在开发阶段立刻暴露 NameError。

```python
def _validate_engine_constants():
    assert MAX_POISON_CHECK_CANDIDATES > 0, "毒检查常量缺失"
    assert POISON_CHECK_RESERVE_MS > SELF_CHECK_TIMEOUT_MS, "常量计算异常"

# 在 __init__ 中调用
_validate_engine_constants()
```

### 3. 收窄异常捕获范围

当前 `except Exception` 吞掉了代码 bug。把常量缺失等开发期错误放到顶层直接抛出来，只捕获引擎正常失败。

**之前：**
```python
except Exception as exc:
    logger.exception("engine recommendation failed: %s", exc)
    engine_move = None
```

**之后：**
```python
except RuntimeError as exc:
    logger.exception("engine recommendation failed: %s", exc)
    engine_move = None
```

> 说明：引擎内部只抛 `RuntimeError`（超时、协议错误）。`NameError`、`AttributeError` 等代码错误会直接抛到顶层，在开发/测试阶段就能发现。

### 4. 回归测试

在 `tests/test_app.py` 加一条极简测试，确保启动时代码路径不炸：

```python
def test_engine_constants_exist_and_sane():
    from app import (
        MAX_POISON_CHECK_CANDIDATES,
        MAX_EXPANDED_POISON_CHECK_CANDIDATES,
        MIN_POISON_CHECK_TIMEOUT_MS,
        SELF_CHECK_TIMEOUT_MS,
        POISON_CHECK_RESERVE_MS,
    )
    assert MAX_POISON_CHECK_CANDIDATES >= 1
    assert MAX_EXPANDED_POISON_CHECK_CANDIDATES >= MAX_POISON_CHECK_CANDIDATES
    assert POISON_CHECK_RESERVE_MS > SELF_CHECK_TIMEOUT_MS >= MIN_POISON_CHECK_TIMEOUT_MS > 0
```

## 不做的事项（避免过度优化）

- **不把常量迁移到 `engine.py`**：当前 `app.py` 是唯一入口，迁移会改变导入链，引入新风险且无实质收益
- **不加类型注解或配置系统**：常量个数少、语义明确，不引入额外的抽象层
- **不做复杂的 UI/Business 分层**：对单文件 TK 应用来说 ROI 低
- **不在 except 中打更复杂的日志判断**：信任 `RuntimeError` 约定即可

## 改动顺序

1. 重新排列常量区并加注释分隔
2. 加入 `_validate_engine_constants()` 并在 `__init__` 调用
3. 收窄 `except Exception` → `except RuntimeError`
4. 新增回归测试 `test_engine_constants_exist_and_sane`
5. 运行 `python -m pytest tests/test_app.py -x` 确认全部通过
