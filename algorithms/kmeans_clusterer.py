"""KMeans 聚类器"""

import logging
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from algorithms.base_clusterer import BaseClusterer
from algorithms._utils import ensure_2d

logger = logging.getLogger(__name__)


class KMeansClusterer(BaseClusterer):
    """基于 sklearn KMeans 的聚类器"""

    def __init__(self, **kwargs: Any) -> None:
        """初始化 KMeans 聚类器

        Args:
            n_clusters: 聚类数，默认 3
            random_state: 随机种子，默认 42
            n_init: 初始化次数，默认 10
            max_iter: 最大迭代次数，默认 300
            **kwargs: 传递给 KMeans 的其他参数
        """
        super().__init__(
            n_clusters=kwargs.pop("n_clusters", 3),
            random_state=kwargs.pop("random_state", 42),
            n_init=kwargs.pop("n_init", 10),
            max_iter=kwargs.pop("max_iter", 300),
            **kwargs,
        )
        self._model: KMeans | None = None

    def fit(self, data: np.ndarray) -> "KMeansClusterer":
        """训练 KMeans 模型

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            self
        """
        data = ensure_2d(data)

        n_samples = data.shape[0]
        n_clusters: int = self._params["n_clusters"]

        # 边界保护：空数据或样本数不足以聚类
        if n_samples == 0:
            logger.warning("输入数据为空，无法聚类")
            self._labels_ = np.array([], dtype=int)
            return self

        if n_samples < n_clusters:
            effective_k = max(1, n_samples)
            logger.warning(f"样本数 ({n_samples}) < 聚类数 ({n_clusters})，自动调整为 {effective_k}")
        else:
            effective_k = n_clusters

        # 构建 KMeans 参数（不修改 self._params，避免污染后续调用）
        fit_params = dict(self._params)
        fit_params["n_clusters"] = effective_k

        self._model = KMeans(**fit_params)
        self._model.fit(data)
        self._labels_ = self._model.labels_
        logger.info(f"KMeans 聚类完成，聚类数: {effective_k}")
        return self

    def predict(self, data: np.ndarray) -> np.ndarray:
        """预测聚类标签

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            聚类标签数组
        """
        data = ensure_2d(data)

        if self._model is None:
            logger.warning("模型未训练")
            self._labels_ = np.zeros(data.shape[0], dtype=int)
            return self._labels_

        self._labels_ = self._model.predict(data)
        return self._labels_
