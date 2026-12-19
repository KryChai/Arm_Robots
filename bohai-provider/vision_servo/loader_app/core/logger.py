"""日志设施。

支持控制台与滚动文件日志。
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s [%(levelname)-7s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_ROOT_LOGGER_NAME = "loader_app"

_configured = False


def setup_logging(log_dir: Path, level: int = logging.INFO) -> None:
    """初始化日志系统，重复调用无副作用。"""
    global _configured
    if _configured:
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(level)
    root.propagate = False

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    rotating = logging.handlers.RotatingFileHandler(
        log_dir / "loader_app.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8")
    rotating.setFormatter(formatter)
    root.addHandler(rotating)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """获取模块日志器，name 一般传 __name__。"""
    if name.startswith(_ROOT_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
