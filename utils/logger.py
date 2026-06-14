"""日志系统配置"""

import os
import logging
import logging.handlers
from pathlib import Path


def setup_logging(log_dir: str | None = None, level: str = "INFO") -> None:
    """配置全局日志系统

    Args:
        log_dir: 日志目录，默认 ~/.signal_analyzer/logs/
        level: 日志级别，默认 INFO
    """
    if log_dir is None:
        log_dir = os.path.expanduser("~/.signal_analyzer/logs")

    # 转为绝对路径，避免相对路径依赖当前工作目录
    log_dir = os.path.abspath(log_dir)
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    log_file = log_path / "app.log"

    # 根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 清除已有的 handler（防止重复）
    root_logger.handlers.clear()

    # 格式化器
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 文件 Handler（带轮转）
    file_handler = logging.handlers.RotatingFileHandler(
        str(log_file),
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # 控制台 Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 设置第三方库日志级别
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    root_logger.info(f"日志系统初始化完成，日志文件: {log_file}")


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的日志器

    Args:
        name: 日志器名称，通常使用 __name__

    Returns:
        logging.Logger 实例
    """
    return logging.getLogger(name)
