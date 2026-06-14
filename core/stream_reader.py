"""流式大文件读取器 — 超出内存阈值时分块处理"""

import logging
from typing import Generator

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SAMPLES: int = 5_000_000    # 每块默认 500 万采样点 (~40MB float64)
MEMORY_THRESHOLD: int = 500_000_000       # 500M 采样点以上启用流式 (~4GB)


def needs_streaming(signal_data) -> bool:
    """判断是否需要流式处理"""
    if signal_data is None:
        return False
    return signal_data.n_samples > MEMORY_THRESHOLD


def stream_windows(
    signal_data,
    channel_idx: int,
    window_size: int,
    overlap_ratio: float,
    chunk_size: int = DEFAULT_CHUNK_SAMPLES,
) -> Generator[np.ndarray, None, None]:
    """流式读取信号并按滑动窗口分批 yield

    对大文件分块读取，每块独立做窗口切分，避免一次性加载全部数据。
    窗口跨块边界时自动保留重叠部分。

    Args:
        signal_data: SignalData 实例
        channel_idx: 通道索引
        window_size: 窗口大小
        overlap_ratio: 重叠率
        chunk_size: 每块读取的采样点数

    Yields:
        窗口矩阵 (n_windows_in_chunk, window_size)
    """
    step = max(1, int(window_size * (1 - overlap_ratio)))
    total = signal_data.n_samples
    overlap_samples = window_size - step  # 块之间需保留的样本
    channel_data = signal_data.get_channel(channel_idx)

    offset = 0
    carryover = np.array([], dtype=np.float64)

    while offset < total:
        end = min(offset + chunk_size, total)
        chunk = channel_data[offset:end]

        # 拼接上一块尾部的数据以保持窗口连续性
        if len(carryover) > 0:
            buffer = np.concatenate([carryover, chunk])
        else:
            buffer = chunk

        # 切分窗口
        windows = _slice_windows(buffer, window_size, step)
        if len(windows) > 0:
            yield windows

        # 保留尾部数据用于下一块拼接
        if end < total and len(buffer) >= overlap_samples:
            carryover = buffer[-overlap_samples:]
        else:
            carryover = np.array([], dtype=np.float64)

        offset = end
        logger.debug(f"流式进度: {offset}/{total} ({100*offset/total:.1f}%)")


def _slice_windows(data: np.ndarray, window_size: int, step: int) -> np.ndarray:
    """单块数据内切分窗口"""
    windows = []
    start = 0
    while start + window_size <= len(data):
        windows.append(data[start:start + window_size])
        start += step
    return np.array(windows) if windows else np.array([])


def stream_incremental_cluster(
    generator: Generator[np.ndarray, None, None],
    clusterer,
    initial_chunk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """流式增量聚类

    先用第一块 fit，后续块 predict。

    Args:
        generator: 流式窗口生成器
        clusterer: 聚类器实例（需支持 fit + predict）
        initial_chunk: 第一块窗口矩阵（用于 fit）

    Returns:
        (all_labels, all_features) — 所有窗口的标签和特征
    """
    all_labels: list[np.ndarray] = []
    all_features: list[np.ndarray] = []

    logger.info("流式增量聚类: 开始 fit 首块...")
    clusterer.fit(initial_chunk)
    labels = clusterer.predict(initial_chunk)
    all_labels.append(labels)
    all_features.append(initial_chunk)

    for i, chunk in enumerate(generator, start=1):
        logger.debug(f"流式 predict 块 #{i}: {chunk.shape[0]} 窗口")
        labels = clusterer.predict(chunk)
        all_labels.append(labels)
        all_features.append(chunk)

    logger.info(f"流式增量聚类完成: {sum(len(l) for l in all_labels)} 总窗口")
    return (
        np.concatenate(all_labels) if all_labels else np.array([], dtype=int),
        np.concatenate(all_features) if all_features else np.array([]),
    )
