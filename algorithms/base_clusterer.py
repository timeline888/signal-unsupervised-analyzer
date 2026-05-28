"""聚类器抽象基类"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseClusterer(ABC):
    """聚类器抽象基类

    所有聚类算法必须继承此类并实现 fit 和 predict 方法。

    Attributes:
        labels_: 聚类标签，训练后可用
        params: 算法参数字典
    """

    def __init__(self, **kwargs: Any) -> None:
        """初始化聚类器

        Args:
            **kwargs: 算法参数
        """
        self._params: dict[str, Any] = dict(kwargs)
        self._labels_: np.ndarray | None = None

    @abstractmethod
    def fit(self, data: np.ndarray) -> "BaseClusterer":
        """训练聚类器

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            self
        """
        ...

    @abstractmethod
    def predict(self, data: np.ndarray) -> np.ndarray:
        """预测聚类标签

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            聚类标签数组，-1 表示噪声点（DBSCAN）
        """
        ...

    def fit_predict(self, data: np.ndarray) -> np.ndarray:
        """训练并预测

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            聚类标签数组
        """
        self.fit(data)
        return self.predict(data)

    def get_params(self) -> dict[str, Any]:
        """获取算法参数

        Returns:
            参数字典
        """
        return dict(self._params)

    def set_params(self, **kwargs: Any) -> "BaseClusterer":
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
        """获取聚类标签"""
        return self._labels_

    @property
    def params(self) -> dict[str, Any]:
        """获取参数字典"""
        return dict(self._params)

    @property
    def n_clusters_(self) -> int:
        """获取聚类数"""
        if self._labels_ is None:
            return 0
        unique = np.unique(self._labels_)
        return len(unique[unique >= 0])

    def __repr__(self) -> str:
        params_str = ", ".join(f"{k}={v}" for k, v in self._params.items())
        return f"{self.__class__.__name__}({params_str})"
