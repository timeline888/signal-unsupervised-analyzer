"""DBSCAN 聚类器"""

import logging
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from algorithms.base_clusterer import BaseClusterer
from algorithms._utils import ensure_2d

logger = logging.getLogger(__name__)


class DBSCANClusterer(BaseClusterer):
    """基于 sklearn DBSCAN 的聚类器"""

    def __init__(self, **kwargs: Any) -> None:
        """初始化 DBSCAN 聚类器

        Args:
            eps: 邻域半径，默认 0.5
            min_samples: 核心点最小邻居数，默认 5
            metric: 距离度量，默认 'euclidean'
            **kwargs: 传递给 DBSCAN 的其他参数
        """
        super().__init__(
            eps=kwargs.pop("eps", 0.5),
            min_samples=kwargs.pop("min_samples", 5),
            metric=kwargs.pop("metric", "euclidean"),
            **kwargs,
        )
        self._model: DBSCAN | None = None

    def fit(self, data: np.ndarray) -> "DBSCANClusterer":
        """训练 DBSCAN 模型

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            self

        Note:
            eps 参数对数据尺度极其敏感。默认值 0.5 假设数据已归一化。
            若使用原始信号特征，建议增大 eps 或先运行归一化预处理。
        """
        data = ensure_2d(data)

        n_samples = data.shape[0]
        if n_samples < 2:
            logger.warning("样本数不足（< 2），无法聚类")
            self._labels_ = np.zeros(n_samples, dtype=int) - 1
            return self

        # 检查数据尺度，若特征值范围偏大则自动归一化
        data_range = float(np.ptp(data))
        if data_range > 10.0:
            logger.warning(
                f"DBSCAN: 数据范围 ({data_range:.1f}) 较大，自动应用 StandardScaler 归一化。"
                f"原始 eps={self._params.get('eps', 0.5)} 基于归一化后数据。"
            )
            data = StandardScaler().fit_transform(data)

        self._model = DBSCAN(**self._params)
        self._labels_ = self._model.fit_predict(data)

        n_clusters = len(set(self._labels_)) - (1 if -1 in self._labels_ else 0)
        n_noise = int(np.sum(self._labels_ == -1))
        logger.info(f"DBSCAN 聚类完成，聚类数: {n_clusters}，噪声点: {n_noise}")
        return self

    def predict(self, data: np.ndarray) -> np.ndarray:
        """预测聚类标签

        DBSCAN 不支持对未见过数据的增量预测，重新执行 fit。

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            聚类标签数组
        """
        logger.warning("DBSCAN 不支持增量预测，将重新执行 fit")
        self.fit(data)
        return self._labels_
