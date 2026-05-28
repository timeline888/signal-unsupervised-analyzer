"""算法层公共工具函数

提供检测器和聚类器共用的数据预处理和分数归一化工具。
"""

import numpy as np


def ensure_2d(data: np.ndarray) -> np.ndarray:
    """将 1D 数组转换为 2D (n_samples, 1)

    Args:
        data: 输入数据 (n_samples,) 或 (n_samples, n_features)

    Returns:
        2D 数组 (n_samples, n_features)
    """
    if data.ndim == 1:
        return data.reshape(-1, 1)
    return data


def normalize_scores(raw_scores: np.ndarray, fallback_labels: np.ndarray) -> np.ndarray:
    """将原始异常分数归一化到 [0, 1]

    值越大表示越异常。处理 score_range == 0 的边界情况。

    Args:
        raw_scores: 原始分数数组（值越大越异常）
        fallback_labels: 异常标签数组，作为降级方案

    Returns:
        归一化到 [0, 1] 的分数数组
    """
    score_range = raw_scores.max() - raw_scores.min()
    if score_range > 0:
        return (raw_scores - raw_scores.min()) / score_range
    else:
        # 所有分数相同时，使用标签作为分数
        return fallback_labels.astype(float)


def invert_and_normalize_scores(raw_scores: np.ndarray, fallback_labels: np.ndarray) -> np.ndarray:
    """取反后归一化异常分数

    用于 sklearn score_samples() 等"越小越异常"的分数。

    Args:
        raw_scores: 原始分数数组（值越小越异常）
        fallback_labels: 异常标签数组

    Returns:
        归一化到 [0, 1] 的分数数组（值越大越异常）
    """
    inverted = -raw_scores
    return normalize_scores(inverted, fallback_labels)
