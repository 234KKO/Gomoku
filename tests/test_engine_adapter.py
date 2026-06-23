from wuziqi_detector.adapters.engine_adapter import PersistentEngineFactory
from wuziqi_detector.engine import EngineSettings


class FakePersistentEngine:
    def __init__(self, path, timeout_ms, settings):
        self.path = path
        self.timeout_ms = timeout_ms
        self.settings = settings
        self.closed = False

    def close(self):
        self.closed = True


def test_factory_reuses_engine_for_same_path():
    factory = PersistentEngineFactory(engine_cls=FakePersistentEngine)

    first = factory.get("engine.exe", timeout_ms=1000, settings=EngineSettings(thread_num=1))
    second = factory.get("engine.exe", timeout_ms=2000, settings=EngineSettings(thread_num=2))

    assert first is second
    assert first.path == "engine.exe"


def test_factory_closes_old_engine_when_path_changes():
    factory = PersistentEngineFactory(engine_cls=FakePersistentEngine)
    first = factory.get("first.exe", timeout_ms=1000, settings=EngineSettings())

    second = factory.get("second.exe", timeout_ms=1000, settings=EngineSettings())

    assert first.closed is True
    assert second.path == "second.exe"


def test_factory_returns_none_for_missing_path():
    factory = PersistentEngineFactory(engine_cls=FakePersistentEngine)

    assert factory.get(None, timeout_ms=1000, settings=EngineSettings()) is None
