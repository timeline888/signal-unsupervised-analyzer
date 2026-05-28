"""信号数据封装类"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from core.signal_io import SignalIO

logger = logging.getLogger(__name__)


class SignalData:
    """信号数据封装类

    支持单通道与多通道信号数据，提供通道访问、段截取、降采样等功能。

    Attributes:
        data: 原始数据 ndarray，shape 为 (n_samples,) 或 (n_channels, n_samples)
        fs: 采样率 (Hz)
        channel_names: 通道名称列表
        time_axis: 时间轴 ndarray
        metadata: 元数据字典
    """

    def __init__(
        self,
        data: np.ndarray,
        fs: float = 1.0,
        channel_names: list[str] | None = None,
        metadata: dict | None = None,
    ) -> None:
        """初始化信号数据

        Args:
            data: 信号数据，1D 或 2D ndarray
            fs: 采样率 (Hz)
            channel_names: 通道名称列表，若为 None 则自动生成
            metadata: 附加元数据
        """
        if data.ndim == 1:
            self._data: np.ndarray = data.reshape(1, -1)
        elif data.ndim == 2:
            self._data: np.ndarray = data.copy()
        else:
            raise ValueError(f"数据维度必须为 1 或 2，当前维度: {data.ndim}")

        self._fs: float = float(fs)
        self._n_channels: int = self._data.shape[0]
        self._n_samples: int = self._data.shape[1]

        # 通道名称
        if channel_names is None:
            self._channel_names: list[str] = [
                f"通道 {i + 1}" for i in range(self._n_channels)
            ]
        else:
            self._channel_names = list(channel_names)
            # 补齐不足的通道名
            while len(self._channel_names) < self._n_channels:
                self._channel_names.append(f"通道 {len(self._channel_names) + 1}")

        # 时间轴
        self._time_axis: np.ndarray = np.arange(self._n_samples) / self._fs

        # 元数据
        self._metadata: dict = metadata if metadata is not None else {}

    # ---- 属性 ----

    @property
    def data(self) -> np.ndarray:
        """原始数据 (n_channels, n_samples)"""
        return self._data

    @property
    def fs(self) -> float:
        """采样率"""
        return self._fs

    @property
    def channel_names(self) -> list[str]:
        """通道名称列表"""
        return self._channel_names

    @property
    def time_axis(self) -> np.ndarray:
        """时间轴 (秒)"""
        return self._time_axis

    @property
    def metadata(self) -> dict:
        """元数据"""
        return self._metadata

    @property
    def n_channels(self) -> int:
        """通道数"""
        return self._n_channels

    @property
    def n_samples(self) -> int:
        """每通道样本数"""
        return self._n_samples

    @property
    def duration(self) -> float:
        """信号时长 (秒)"""
        return self._n_samples / self._fs

    # ---- 静态工厂方法 ----

    @staticmethod
    def load_from_file(filepath: str) -> "SignalData":
        """从文件加载信号数据

        根据文件扩展名自动选择合适的加载方法。

        Args:
            filepath: 文件路径

        Returns:
            SignalData 实例

        Raises:
            ValueError: 不支持的文件格式
            FileNotFoundError: 文件不存在
        """
        io = SignalIO()
        ext = filepath.lower().split(".")[-1]

        if ext == "mat":
            data, fs, ch_names, meta = io.load_mat(filepath)
        elif ext == "csv":
            data, fs, ch_names, meta = io.load_csv(filepath)
        elif ext == "txt":
            data, fs, ch_names, meta = io.load_txt(filepath)
        elif ext == "wav":
            data, fs, ch_names, meta = io.load_wav(filepath)
        else:
            raise ValueError(f"不支持的文件格式: .{ext}")

        return SignalData(data=data, fs=fs, channel_names=ch_names, metadata=meta)

    # ---- 方法 ----

    def get_channel(self, idx: int) -> np.ndarray:
        """获取指定通道的数据

        Args:
            idx: 通道索引

        Returns:
            1D ndarray，该通道的样本数据
        """
        if idx < 0 or idx >= self._n_channels:
            raise IndexError(f"通道索引 {idx} 超出范围 [0, {self._n_channels - 1}]")
        return self._data[idx, :].copy()

    def get_segment(self, start: float, end: float) -> "SignalData":
        """截取时间段

        Args:
            start: 起始时间 (秒)
            end: 结束时间 (秒)

        Returns:
            新的 SignalData 实例
        """
        start_idx = int(start * self._fs)
        end_idx = int(end * self._fs)
        start_idx = max(0, min(start_idx, self._n_samples - 1))
        end_idx = max(start_idx + 1, min(end_idx, self._n_samples))

        new_data = self._data[:, start_idx:end_idx]
        new_metadata = dict(self._metadata)
        new_metadata["segment"] = (start, end)

        return SignalData(
            data=new_data,
            fs=self._fs,
            channel_names=list(self._channel_names),
            metadata=new_metadata,
        )

    def downsample(self, factor: int) -> "SignalData":
        """降采样

        Args:
            factor: 降采样因子（必须为正整数）

        Returns:
            降采样后的 SignalData 实例
        """
        if factor < 1:
            raise ValueError(f"降采样因子必须 >= 1，当前值: {factor}")
        if factor == 1:
            return SignalData(
                data=self._data.copy(),
                fs=self._fs,
                channel_names=list(self._channel_names),
                metadata=dict(self._metadata),
            )

        new_data = self._data[:, ::factor]
        new_metadata = dict(self._metadata)
        new_metadata["downsample_factor"] = factor

        return SignalData(
            data=new_data,
            fs=self._fs / factor,
            channel_names=list(self._channel_names),
            metadata=new_metadata,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """转换为 pandas DataFrame

        Returns:
            包含时间列和各通道数据的 DataFrame
        """
        df_data: dict[str, np.ndarray] = {"time": self._time_axis}
        for i, name in enumerate(self._channel_names):
            df_data[name] = self._data[i, :]
        return pd.DataFrame(df_data)

    def __repr__(self) -> str:
        return (
            f"SignalData(n_channels={self._n_channels}, n_samples={self._n_samples}, "
            f"fs={self._fs:.1f}Hz, duration={self.duration:.3f}s)"
        )

    def __len__(self) -> int:
        return self._n_samples
