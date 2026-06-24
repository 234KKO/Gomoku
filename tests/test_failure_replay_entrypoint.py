import importlib


def test_failure_replay_module_imports_without_pyside6_side_effects():
    module = importlib.import_module("wuziqi_detector.ui.failure_replay")

    assert callable(module.main)
    assert callable(module.run_replay_viewer)


def test_failure_replay_default_title_is_human_readable():
    module = importlib.import_module("wuziqi_detector.ui.failure_replay")

    assert module.WINDOW_TITLE == "失败棋谱库 / 复盘"
