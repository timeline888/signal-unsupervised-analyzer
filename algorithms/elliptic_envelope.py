"""Elliptic Envelope（椭圆包络）异常检测器"""

import logging
from typing import Any

import numpy as np
from sklearn.covariance import EllipticEnvelope

from algorithms.base_detector import BaseDetector
from algorithms._utils import ensure_2d, invert_and_normalize_scores

logger = logging.getLogger(__name__)


class EllipticEnvelopeDetector(BaseDetector):
    """基于椭圆包络（鲁棒协方差估计）的异常检测器

    假设正常数据服从多元高斯分布，用鲁棒协方差估计（MCD）拟合一个椭圆包络。
    落在椭圆外部的点被标记为异常。

    特点：
    - 适合近似高斯分布的数据
    - 对特征之间的相关性建模（椭圆可以倾斜）
    - 支持自定义 support_fraction 控制鲁棒性
    - 计算复杂度较高（MCD 需要迭代求解），适合中小规模数据
    """

    def __init__(self, **kwargs: Any) -> None:
        """初始化 Elliptic Envelope 检测器

        Args:
            contamination: 异常比例，默认 0.1
            support_fraction: 用于估计协方差的数据比例，默认 None（自动）
            random_state: 随机种子，默认 42
            **kwargs: 传递给 EllipticEnvelope 的其他参数
        """
        super().__init__(
            contamination=kwargs.pop("contamination", 0.1),
            support_fraction=kwargs.pop("support_fraction", None),
            random_state=kwargs.pop("random_state", 42),
            **kwargs,
        )
        self._model: EllipticEnvelope | None = None

    def fit(self, data: np.ndarray) -> "EllipticEnvelopeDetector":
        """训练椭圆包络模型

        Args:
            data: 训练数据 (n_samples, n_features)

        Returns:
            self
        """
        data = ensure_2d(data)

        n_samples, n_features = data.shape
        if n_samples < 3:
            logger.warning("样本数不足（< 3），无法训练 EllipticEnvelope")
            self._model = None
            return self

        if n_features > n_samples:
            logger.warning(
                f"特征数 ({n_features}) > 样本数 ({n_samples})，"
                f"协方差矩阵可能奇异，建议降维或增大窗口重叠率"
            )

        self._model = EllipticEnvelope(**self._params)
        self._labels_ = self._model.fit_predict(data)

        # EllipticEnvelope 输出: 1=正常, -1=异常 → 转换为: 0=正常, 1=异常
        self._labels_ = (self._labels_ == -1).astype(int)

        # 获取异常分数（Mahalanobis 距离）
        try:
            raw_scores = self._model.decision_function(data)
            self._scores_ = invert_and_normalize_scores(raw_scores, self._labels_)
        except Exception:
            self._scores_ = self._labels_.astype(float)

        n_anomalies = int(self._labels_.sum())
        logger.info(
            f"EllipticEnvelope 检测完成，样本数: {n_samples}，"
            f"特征数: {n_features}，异常点: {n_anomalies}"
        )
        return self

    def predict(self, data: np.ndarray) -> np.ndarray:
        """预测异常标签

        Args:
            data: 测试数据 (n_samples, n_features)

        Returns:
            异常标签数组，0=正常，1=异常
        """
        data = ensure_2d(data)

        if self._model is None:
            logger.warning("模型未训练，返回全正常")
            self._labels_ = np.zeros(data.shape[0], dtype=int)
            self._scores_ = np.zeros(data.shape[0])
            return self._labels_

        raw_labels = self._model.predict(data)
        self._labels_ = (raw_labels == -1).astype(int)

        try:
            raw_scores = self._model.decision_function(data)
            self._scores_ = invert_and_normalize_scores(raw_scores, self._labels_)
        except Exception:
            self._scores_ = self._labels_.astype(float)

        return self._labels_
