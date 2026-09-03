from __future__ import annotations

import logging
import sys
from typing import Final

from .dist_utils import get_rank


DEFAULT_FORMAT: Final = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT: Final = "%Y-%m-%d %H:%M:%S"
LOGGER_NAME: Final = "colbert"
logging_enabled = True


class RankZeroFilter(logging.Filter):
    """Allow enabled log records emitted by the main process."""

    def filter(self, record: logging.LogRecord) -> bool:
        return logging_enabled and get_rank() == 0


def configure_logging(
    level: int | str = logging.INFO,
    *,
    enabled: bool = True,
) -> logging.Logger:
    """Configure and return the project logger.

    The configuration is idempotent: repeated calls update the existing console
    handler instead of adding duplicate handlers.
    """

    global logging_enabled

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    logger.disabled = False
    logging_enabled = enabled

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATE_FORMAT)
        )
        handler.addFilter(RankZeroFilter())
        logger.addHandler(handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a project logger, configuring logging on first use."""

    root_logger = logging.getLogger(LOGGER_NAME)
    if not root_logger.handlers:
        configure_logging()

    if not name or name == LOGGER_NAME:
        return root_logger
    if name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def set_log_level(level: int | str) -> None:
    """Set the minimum level for all project loggers."""

    configure_logging(level=level, enabled=is_logging_enabled())


def set_logging_enabled(enabled: bool) -> None:
    """Globally enable or disable project logging."""

    global logging_enabled

    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        configure_logging(enabled=enabled)
    else:
        logging_enabled = enabled


def is_logging_enabled() -> bool:
    """Return whether project logging is currently enabled."""

    return logging_enabled
