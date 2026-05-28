"""LOF (Local Outlier Factor) 局部异常因子检测器"""

import logging
from typing import Any

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from algorithms.base_detector import BaseDetector
from algorithms._utils import ensure_2d, invert_and_normalize_scores

logger = logging.getLogger(__name__)


class LOFDetector(BaseDetector):
    """基于 Local Outlier Factor 的异常检测器

    LOF 通过比较每个样本的局部密度与其 k 近邻的局部密度来识别异常。
    密度显著低于邻居的样本被标记为异常。

    特点：
    - 基于密度，能检测不同密度区域的局部异常
    - 与 Isolation Forest（全局异常）互补
    - 对高维数据性能下降（维度灾难）
    - 计算复杂度 O(n² log n)，适合中小规模数据
    """

    def __init__(self, **kwargs: Any) -> None:
        """初始化 LOF 检测器

        Args:
            n_neighbors: 近邻数，默认 20
            contamination: 异常比例，默认 0.1
            metric: 距离度量，默认 'minkowski'
            **kwargs: 传递给 LOF 的其他参数
        """
        super().__init__(
            n_neighbors=kwargs.pop("n_neighbors", 20),
            contamination=kwargs.pop("contamination", 0.1),
            metric=kwargs.pop("metric", "minkowski"),
            novelty=False,  # 固定为 False，使用 fit_predict 模式
            **kwargs,
        )
        self._model: LocalOutlierFactor | None = None

    def fit(self, data: np.ndarray) -> "LOFDetector":
        """训练 LOF 模型并预测

        LOF 的 fit_predict 模式在 fit 时直接输出标签。

        Args:
            data: 训练数据 (n_samples, n_features)

        Returns:
            self
        """
        data = ensure_2d(data)

        n_samples = data.shape[0]
        n_neighbors = self._params.get("n_neighbors", 20)
        if n_samples < n_neighbors + 1:
            logger.warning(
                f"样本数 ({n_samples}) < 近邻数+1 ({n_neighbors}+1)，"
                f"自动调整 n_neighbors 为 {max(1, n_samples - 1)}"
            )
            self._params["n_neighbors"] = max(1, n_samples - 1)

        self._model = LocalOutlierFactor(**self._params)
        self._labels_ = self._model.fit_predict(data)

        # LOF 输出: 1=正常, -1=异常 → 转换为: 0=正常, 1=异常
        self._labels_ = (self._labels_ == -1).astype(int)

        # LOF 分数: 负值 = 更异常（负 outlier factor）
        try:
            raw_scores = self._model.negative_outlier_factor_
            self._scores_ = invert_and_normalize_scores(raw_scores, self._labels_)
        except Exception:
            self._scores_ = self._labels_.astype(float)

        n_anomalies = int(self._labels_.sum())
        logger.info(
            f"LOF 检测完成，样本数: {n_samples}，异常点: {n_anomalies}"
        )
        return self

    def predict(self, data: np.ndarray) -> np.ndarray:
        """预测异常标签（对新数据重新 fit_predict）

        Args:
            data: 测试数据 (n_samples, n_features)

        Returns:
            异常标签数组，0=正常，1=异常
        """
        logger.debug("LOF 不支持增量预测，将重新执行 fit")
        self.fit(data)
        return self._labels_
