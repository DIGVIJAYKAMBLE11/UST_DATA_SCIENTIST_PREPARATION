"""
Centralised logging configuration.

Uses loguru for rich, structured log output with file rotation.
"""
import sys
import logging
from pathlib import Path
from loguru import logger as _loguru_logger


_CONFIGURED = False


def setup_logging(
    level: str = "INFO",
    log_dir: str = "logs",
    log_file: str = "pipeline.log",
    rotation: str = "10 MB",
    retention: str = "30 days",
    serialize: bool = False,
) -> None:
    """
    Configure loguru sink for console and rotating file output.

    Args:
        level:      Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_dir:    Directory for log files (created if absent).
        log_file:   Log filename.
        rotation:   File rotation trigger (size or time string, e.g. "10 MB").
        retention:  How long to keep rotated files.
        serialize:  If True, emit JSON-structured logs (useful for log aggregators).
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Remove default sink
    _loguru_logger.remove()

    # Console sink — human-readable
    _loguru_logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    # File sink — structured / rotating
    _loguru_logger.add(
        Path(log_dir) / log_file,
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} — {message}",
        rotation=rotation,
        retention=retention,
        compression="zip",
        serialize=serialize,
        backtrace=True,
        diagnose=True,
    )

    _CONFIGURED = True


def get_logger(name: str, level: str = "INFO") -> "logging.Logger":
    """
    Return a standard-library logger that forwards to loguru.

    This allows third-party libraries (sklearn, torch, etc.) that
    expect a ``logging.Logger`` to integrate seamlessly.

    Args:
        name:  Logger name (usually ``__name__``).
        level: Minimum log level.

    Returns:
        A ``logging.Logger`` instance backed by loguru.
    """
    setup_logging(level=level)

    class _InterceptHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                lvl = _loguru_logger.level(record.levelname).name
            except ValueError:
                lvl = record.levelno  # type: ignore[assignment]

            frame, depth = logging.currentframe(), 2
            while frame and frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back  # type: ignore[assignment]
                depth += 1

            _loguru_logger.opt(depth=depth, exception=record.exc_info).log(
                lvl, record.getMessage()
            )

    std_logger = logging.getLogger(name)
    if not std_logger.handlers:
        std_logger.handlers = [_InterceptHandler()]
        std_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        std_logger.propagate = False

    return std_logger
