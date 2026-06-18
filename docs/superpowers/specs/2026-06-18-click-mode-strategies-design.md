# 落子方式下拉框设计

## 背景

当前自动落子只有单击和双击两种方式，设置弹窗使用单选按钮。部分平台需要先把鼠标移到目标交叉点，等棋盘显示预落子的红框后，再点击才会真正落子。后续也可能出现更多平台特有的输入序列。

## 目标

把“落子方式”改成下拉框，并用稳定的内部 key 映射到具体鼠标动作。默认行为仍为单击，已有单击和双击流程不变。

## 方案

新增三个落子方式：

- `single`: 单击落子
- `double`: 双击落子
- `hover_then_click`: 先移动到落点，等待红框后单击
- `hover_then_double_click`: 先移动到落点，等待红框后双击

设置弹窗用中文名称作为下拉框选项，应用内部用独立变量保存稳定 key。点击执行逻辑集中在 `WuziqiDetectorApp._click_screen_point` 和模块级 `click_screen_point`。预落子方式会先把落点所在窗口切到前台，再移动鼠标，等待 0.45 秒让平台显示红框，随后优先用 Windows `SendInput` 发送左键按下和抬起，并按住 0.06 秒，尽量贴近真人点击节奏。如果 `SendInput` 不可用，再回退到旧的 `mouse_event`。

## 测试

更新 `tests/test_app.py`：

- 设置弹窗暴露中文下拉框，选项包含三种落子方式。
- `_click_screen_point` 根据 key 调用点击函数，并把 `hover_then_click` 传给底层执行。
- 底层 `click_screen_point` 在 Windows API 替身下验证事件顺序：移动鼠标，等待，左键按下，左键抬起。
