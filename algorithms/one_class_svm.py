"""One-Class SVM 异常检测器"""

import logging
from typing import Any

import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

from algorithms.base_detector import BaseDetector
from algorithms._utils import ensure_2d, invert_and_normalize_scores

logger = logging.getLogger(__name__)


class OneClassSVMDetector(BaseDetector):
    """基于 sklearn OneClassSVM 的异常检测器

    将 OneClassSVM 的输出（1=正常, -1=异常）转换为统一格式（0=正常, 1=异常）。
    """

    def __init__(self, **kwargs: Any) -> None:
        """初始化 One-Class SVM 检测器

        Args:
            nu: 异常比例上界，默认 0.05
            kernel: 核函数，默认 'rbf'
            gamma: 核系数，默认 'scale'
            tol: 容忍度，默认 0.001
            **kwargs: 传递给 OneClassSVM 的其他参数
        """
        super().__init__(
            nu=kwargs.pop("nu", 0.05),
            kernel=kwargs.pop("kernel", "rbf"),
            gamma=kwargs.pop("gamma", "scale"),
            tol=kwargs.pop("tol", 0.001),
            **kwargs,
        )
        self._model: OneClassSVM | None = None
        self._scaler: StandardScaler | None = None

    def fit(self, data: np.ndarray) -> "OneClassSVMDetector":
        """训练 One-Class SVM 模型

        Args:
            data: 训练数据 (n_samples, n_features)

        Returns:
            self
        """
        data = ensure_2d(data)

        n_samples = data.shape[0]
        if n_samples < 2:
            logger.warning("样本数不足（< 2），无法训练 OneClassSVM")
            self._model = None
            return self

        # RBF 核对特征尺度敏感，自动应用 StandardScaler 归一化
        kernel = self._params.get("kernel", "rbf")
        self._scaler = StandardScaler() if kernel == "rbf" else None
        if self._scaler is not None:
            data = self._scaler.fit_transform(data)
            logger.debug(f"OneClassSVM: 应用 StandardScaler 归一化 ({data.shape[0]} 样本, {data.shape[1]} 特征)")

        self._model = OneClassSVM(**self._params)
        self._model.fit(data)
        logger.info(f"OneClassSVM 训练完成，样本数: {n_samples}，特征数: {data.shape[1]}")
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

        # 应用与训练时相同的归一化
        if self._scaler is not None:
            data = self._scaler.transform(data)

        # OneClassSVM 输出: 1=正常, -1=异常
        raw_labels = self._model.predict(data)
        # 转换为: 0=正常, 1=异常
        self._labels_ = (raw_labels == -1).astype(int)

        # 获取异常分数（负值表示更异常，取反后归一化）
        try:
            raw_scores = self._model.score_samples(data)
            self._scores_ = invert_and_normalize_scores(raw_scores, self._labels_)
        except Exception:
            self._scores_ = self._labels_.astype(float)

        return self._labels_
