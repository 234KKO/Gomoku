from __future__ import annotations

from pathlib import Path

from wuziqi_detector.engine import EngineSettings, PersistentGomocupEngine


class PersistentEngineFactory:
    def __init__(self, engine_cls=PersistentGomocupEngine):
        self._engine_cls = engine_cls
        self._engine_path: str | None = None
        self._engine = None

    def get(
        self,
        engine_path: str | Path | None,
        *,
        timeout_ms: int,
        settings: EngineSettings,
    ):
        if engine_path is None:
            return None
        path_text = str(engine_path)
        if self._engine is not None and self._engine_path == path_text:
            return self._engine
        self.close()
        self._engine_path = path_text
        self._engine = self._engine_cls(path_text, timeout_ms=timeout_ms, settings=settings)
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
        self._engine = None
        self._engine_path = None
