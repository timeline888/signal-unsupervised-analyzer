"""GMM (Gaussian Mixture Model) 高斯混合模型聚类器"""

import logging
from typing import Any

import numpy as np
from sklearn.mixture import GaussianMixture

from algorithms.base_clusterer import BaseClusterer
from algorithms._utils import ensure_2d

logger = logging.getLogger(__name__)


class GMMClusterer(BaseClusterer):
    """基于高斯混合模型 (GMM) 的聚类器

    GMM 假设数据由多个高斯分布混合生成，通过 EM 算法估计每个簇的
    均值、协方差和权重。输出软聚类（概率归属）而非硬聚类。

    特点：
    - **概率聚类**：每个样本输出属于各簇的概率（软分配）
    - 簇形状为椭圆（完整协方差矩阵），比 KMeans（球形）更灵活
    - 输出 BIC/AIC，辅助比较不同 n_components 的模型
    - 对初始值敏感，建议多次随机重启（n_init）
    """

    def __init__(self, **kwargs: Any) -> None:
        """初始化 GMM 聚类器

        Args:
            n_components: 高斯分量数（簇数），默认 3
            covariance_type: 协方差类型，默认 'full'
                             'full'=完整, 'tied'=共享, 'diag'=对角, 'spherical'=球形
            max_iter: EM 最大迭代次数，默认 100
            n_init: 随机初始化次数（选最优），默认 5
            random_state: 随机种子，默认 42
            **kwargs: 传递给 GaussianMixture 的其他参数
        """
        super().__init__(
            n_components=kwargs.pop("n_components", 3),
            covariance_type=kwargs.pop("covariance_type", "full"),
            max_iter=kwargs.pop("max_iter", 100),
            n_init=kwargs.pop("n_init", 5),
            random_state=kwargs.pop("random_state", 42),
            **kwargs,
        )
        self._model: GaussianMixture | None = None

    def fit(self, data: np.ndarray) -> "GMMClusterer":
        """训练 GMM 模型

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            self
        """
        data = ensure_2d(data)

        n_samples = data.shape[0]
        if n_samples == 0:
            logger.warning("输入数据为空，无法聚类")
            self._labels_ = np.array([], dtype=int)
            return self

        n_components = self._params.get("n_components", 3)
        if n_samples < n_components:
            effective_k = max(1, n_samples)
            logger.warning(
                f"样本数 ({n_samples}) < 分量数 ({n_components})，"
                f"自动调整为 {effective_k}"
            )
            fit_params = dict(self._params)
            fit_params["n_components"] = effective_k
        else:
            fit_params = self._params

        self._model = GaussianMixture(**fit_params)
        self._model.fit(data)
        self._labels_ = self._model.predict(data)

        # GMM 额外输出
        try:
            self._probabilities = self._model.predict_proba(data)
            self._bic = self._model.bic(data)
            self._aic = self._model.aic(data)
            logger.info(
                f"GMM 聚类完成，分量数: {fit_params.get('n_components', n_components)}，"
                f"BIC: {self._bic:.1f}, AIC: {self._aic:.1f}"
            )
        except Exception:
            self._probabilities = None
            self._bic = None
            self._aic = None
            logger.info(
                f"GMM 聚类完成，分量数: {fit_params.get('n_components', n_components)}"
            )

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

    def predict_proba(self, data: np.ndarray) -> np.ndarray | None:
        """预测各样本属于各簇的概率

        Args:
            data: 特征数据 (n_samples, n_features)

        Returns:
            概率矩阵 (n_samples, n_components)，每行和为 1
        """
        if self._model is None:
            return None
        return self._model.predict_proba(ensure_2d(data))

    @property
    def bic(self) -> float | None:
        """模型的 BIC (Bayesian Information Criterion) 值"""
        return getattr(self, "_bic", None)

    @property
    def aic(self) -> float | None:
        """模型的 AIC (Akaike Information Criterion) 值"""
        return getattr(self, "_aic", None)
