"""全局配置管理 - 单例模式"""

import os
from pathlib import Path
from typing import Any

import yaml


class Settings:
    """单例配置管理类，负责加载和提供配置访问"""

    _instance: "Settings | None" = None
    _initialized: bool = False

    def __new__(cls) -> "Settings":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._data: dict[str, Any] = {}
        self._config_dir: Path = Path(__file__).parent
        self._initialized = True

    def load(self, config_file: str | None = None) -> None:
        """加载 YAML 配置文件

        Args:
            config_file: 配置文件路径，默认为同目录下的 defaults.yaml
        """
        if config_file is None:
            config_file = str(self._config_dir / "defaults.yaml")

        with open(config_file, "r", encoding="utf-8") as f:
            self._data = yaml.safe_load(f) or {}

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值，支持点号分隔的多级键

        Args:
            key: 配置键，如 "algorithms.isolation_forest.n_estimators"
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split(".")
        value = self._data
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        return value

    def set(self, key: str, value: Any) -> None:
        """设置配置值

        Args:
            key: 配置键，支持点号分隔
            value: 要设置的值
        """
        keys = key.split(".")
        target = self._data
        for k in keys[:-1]:
            if k not in target or not isinstance(target[k], dict):
                target[k] = {}
            target = target[k]
        target[keys[-1]] = value

    def get_algorithm_params(self, algorithm_name: str) -> dict[str, Any]:
        """获取指定算法的默认参数

        Args:
            algorithm_name: 算法名称，如 "isolation_forest"

        Returns:
            算法参数字典
        """
        return self.get(f"algorithms.{algorithm_name}", {})

    def get_preprocessing_params(self) -> dict[str, Any]:
        """获取预处理默认参数"""
        return self.get("preprocessing", {})

    def get_all(self) -> dict[str, Any]:
        """获取全部配置数据"""
        return self._data.copy()

    @property
    def config_dir(self) -> Path:
        """配置文件目录"""
        return self._config_dir
