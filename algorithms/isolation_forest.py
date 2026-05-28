"""Isolation Forest 异常检测器"""

import logging
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest

from algorithms.base_detector import BaseDetector
from algorithms._utils import ensure_2d, invert_and_normalize_scores

logger = logging.getLogger(__name__)


class IsolationForestDetector(BaseDetector):
    """基于 sklearn IsolationForest 的异常检测器

    将 IsolationForest 的输出（1=正常, -1=异常）转换为统一格式（0=正常, 1=异常）。
    """

    def __init__(self, **kwargs: Any) -> None:
        """初始化 Isolation Forest 检测器

        Args:
            contamination: 异常比例，默认 'auto'
            n_estimators: 树的数量，默认 100
            max_samples: 每棵树采样数，默认 'auto'
            random_state: 随机种子，默认 42
            n_jobs: 并行任务数，默认 -1
            **kwargs: 传递给 IsolationForest 的其他参数
        """
        super().__init__(
            contamination=kwargs.pop("contamination", "auto"),
            n_estimators=kwargs.pop("n_estimators", 100),
            max_samples=kwargs.pop("max_samples", "auto"),
            random_state=kwargs.pop("random_state", 42),
            n_jobs=kwargs.pop("n_jobs", -1),
            **kwargs,
        )
        self._model: IsolationForest | None = None

    def fit(self, data: np.ndarray) -> "IsolationForestDetector":
        """训练 Isolation Forest 模型

        Args:
            data: 训练数据 (n_samples, n_features)

        Returns:
            self
        """
        data = ensure_2d(data)

        n_samples = data.shape[0]
        if n_samples < 2:
            logger.warning("样本数不足（< 2），无法训练 IsolationForest")
            self._model = None
            return self

        self._model = IsolationForest(**self._params)
        self._model.fit(data)
        logger.info(f"IsolationForest 训练完成，样本数: {n_samples}，特征数: {data.shape[1]}")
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

        # IsolationForest 输出: 1=正常, -1=异常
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
