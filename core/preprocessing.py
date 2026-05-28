"""信号预处理模块"""

import logging
from typing import Callable

import numpy as np
from scipy import signal as scipy_signal

logger = logging.getLogger(__name__)


class Preprocessor:
    """信号预处理器

    提供去趋势、归一化、降采样等预处理方法，支持流水线执行。
    """

    @staticmethod
    def detrend(data: np.ndarray, method: str = "linear") -> np.ndarray:
        """去趋势处理

        Args:
            data: 输入信号 (n_channels, n_samples) 或 (n_samples,)
            method: 去趋势方法，'linear' 或 'constant'

        Returns:
            去趋势后的信号
        """
        was_1d = data.ndim == 1
        if was_1d:
            data = data.reshape(1, -1)

        if method == "constant":
            result = data - np.mean(data, axis=1, keepdims=True)
        else:
            result = scipy_signal.detrend(data, axis=1, type=method)

        if was_1d:
            result = result.flatten()
        return result

    @staticmethod
    def normalize(data: np.ndarray, method: str = "minmax") -> np.ndarray:
        """归一化处理

        Args:
            data: 输入信号 (n_channels, n_samples) 或 (n_samples,)
            method: 归一化方法，'minmax' 或 'zscore'

        Returns:
            归一化后的信号
        """
        was_1d = data.ndim == 1
        if was_1d:
            data = data.reshape(1, -1)

        if method == "zscore":
            std = np.std(data, axis=1, keepdims=True, ddof=1)  # 样本标准差 (N-1)
            std[std == 0] = 1.0
            result = (data - np.mean(data, axis=1, keepdims=True)) / std
        else:  # minmax
            mins = np.min(data, axis=1, keepdims=True)
            maxs = np.max(data, axis=1, keepdims=True)
            ranges = maxs - mins
            ranges[ranges == 0] = 1.0
            result = (data - mins) / ranges

        if was_1d:
            result = result.flatten()
        return result

    @staticmethod
    def downsample(data: np.ndarray, factor: int) -> np.ndarray:
        """降采样

        使用 scipy.signal.decimate 进行有抗混叠滤波的降采样，
        若 factor 过大则回退到简单采样。

        Args:
            data: 输入信号 (n_channels, n_samples) 或 (n_samples,)
            factor: 降采样因子

        Returns:
            降采样后的信号
        """
        if factor <= 1:
            return data.copy()

        was_1d = data.ndim == 1
        if was_1d:
            data = data.reshape(1, -1)

        n_channels, n_samples = data.shape
        if n_samples // factor < 10:
            logger.warning(f"降采样因子 {factor} 过大，样本数将少于 10，使用简单采样")
            result = data[:, ::factor]
        else:
            try:
                result = np.array([
                    scipy_signal.decimate(data[i, :], factor, ftype="fir")
                    for i in range(n_channels)
                ])
            except Exception:
                logger.warning("抗混叠降采样失败，回退到简单采样")
                result = data[:, ::factor]

        if was_1d:
            result = result.flatten()
        return result

    @classmethod
    def pipeline(cls, data: np.ndarray, steps: list[dict]) -> np.ndarray:
        """按序执行预处理步骤

        Args:
            data: 输入信号
            steps: 预处理步骤列表，每步为 {"method": str, "params": dict}
                   支持: detrend, normalize_minmax, normalize_zscore, downsample

        Returns:
            处理后的信号

        Example:
            >>> Preprocessor.pipeline(data, [
            ...     {"method": "detrend", "params": {"method": "linear"}},
            ...     {"method": "normalize_minmax"},
            ...     {"method": "downsample", "params": {"factor": 4}},
            ... ])
        """
        result = data.copy()
        for step in steps:
            method_name = step.get("method", "")
            params = step.get("params", {})

            if method_name == "detrend":
                result = cls.detrend(result, **params)
            elif method_name in ("normalize_minmax", "normalize"):
                result = cls.normalize(result, method="minmax")
            elif method_name == "normalize_zscore":
                result = cls.normalize(result, method="zscore")
            elif method_name == "downsample":
                result = cls.downsample(result, **params)
            else:
                logger.warning(f"未知预处理步骤: {method_name}，已跳过")

        return result
