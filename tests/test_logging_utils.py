import logging
from logging.handlers import RotatingFileHandler

from wuziqi_detector.logging_utils import configure_logging


def test_configure_logging_uses_small_rotating_file_handler(tmp_path):
    log_file = configure_logging(tmp_path)
    handlers = logging.getLogger().handlers

    assert log_file == tmp_path / "wuziqi_detector.log"
    assert len(handlers) == 1
    assert isinstance(handlers[0], RotatingFileHandler)
    assert handlers[0].maxBytes == 2 * 1024 * 1024
    assert handlers[0].backupCount == 3
