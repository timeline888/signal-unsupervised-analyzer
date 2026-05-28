"""异常检测器抽象基类"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseDetector(ABC):
    """异常检测器抽象基类

    所有异常检测算法必须继承此类并实现 fit 和 predict 方法。

    Attributes:
        labels_: 预测标签，训练后可用
        scores_: 异常分数，训练后可用
        params: 算法参数字典
    """

    def __init__(self, **kwargs: Any) -> None:
        """初始化检测器

        Args:
            **kwargs: 算法参数
        """
        self._params: dict[str, Any] = dict(kwargs)
        self._labels_: np.ndarray | None = None
        self._scores_: np.ndarray | None = None

    @abstractmethod
    def fit(self, data: np.ndarray) -> "BaseDetector":
        """训练检测器

        Args:
            data: 训练数据 (n_samples, n_features)

        Returns:
            self
        """
        ...

    @abstractmethod
    def predict(self, data: np.ndarray) -> np.ndarray:
        """预测异常标签

        Args:
            data: 测试数据 (n_samples, n_features)

        Returns:
            异常标签数组，0=正常，1=异常
        """
        ...

    def fit_predict(self, data: np.ndarray) -> np.ndarray:
        """训练并预测

        Args:
            data: 数据 (n_samples, n_features)

        Returns:
            异常标签数组，0=正常，1=异常
        """
        self.fit(data)
        return self.predict(data)

    def get_params(self) -> dict[str, Any]:
        """获取算法参数

        Returns:
            参数字典
        """
        return dict(self._params)

    def set_params(self, **kwargs: Any) -> "BaseDetector":
        """设置算法参数

        Args:
            **kwargs: 参数键值对

        Returns:
            self
        """
        self._params.update(kwargs)
        return self

    @property
    def labels_(self) -> np.ndarray | None:
        """获取预测标签"""
        return self._labels_

    @property
    def scores_(self) -> np.ndarray | None:
        """获取异常分数"""
        return self._scores_

    @property
    def params(self) -> dict[str, Any]:
        """获取参数字典"""
        return dict(self._params)

    def __repr__(self) -> str:
        params_str = ", ".join(f"{k}={v}" for k, v in self._params.items())
        return f"{self.__class__.__name__}({params_str})"
