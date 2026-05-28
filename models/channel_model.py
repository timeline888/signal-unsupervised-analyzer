"""通道管理数据模型"""

import logging
from typing import Optional

from PyQt6.QtCore import QObject, pyqtSignal

logger = logging.getLogger(__name__)


class ChannelModel(QObject):
    """通道管理模型

    管理当前激活的通道、分析模式和通道标签。

    信号:
        mode_changed: 分析模式变更时发射
        active_channel_changed: 激活通道变更时发射
    """

    mode_changed = pyqtSignal(str)
    active_channel_changed = pyqtSignal(int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._n_channels: int = 0
        self._active_channel: int = 0
        self._analysis_mode: str = "independent"  # 'independent' | 'merged'
        self._channel_labels: list[str] = []

    # ---- 属性 ----

    @property
    def n_channels(self) -> int:
        """通道总数"""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, value: int) -> None:
        self._n_channels = max(0, value)
        # 更新通道标签
        if len(self._channel_labels) < self._n_channels:
            for i in range(len(self._channel_labels), self._n_channels):
                self._channel_labels.append(f"通道 {i + 1}")

    @property
    def active_channel(self) -> int:
        """当前激活通道索引"""
        return self._active_channel

    @active_channel.setter
    def active_channel(self, value: int) -> None:
        if value < 0:
            value = 0
        if value >= self._n_channels and self._n_channels > 0:
            value = self._n_channels - 1
        if value != self._active_channel:
            self._active_channel = value
            self.active_channel_changed.emit(value)

    @property
    def analysis_mode(self) -> str:
        """分析模式"""
        return self._analysis_mode

    @property
    def channel_labels(self) -> list[str]:
        """通道标签列表"""
        return self._channel_labels

    @channel_labels.setter
    def channel_labels(self, labels: list[str]) -> None:
        self._channel_labels = list(labels)
        self._n_channels = len(labels)

    # ---- 方法 ----

    def set_mode(self, mode: str) -> None:
        """设置分析模式

        Args:
            mode: 'independent'（独立通道分析）或 'merged'（合并通道分析）

        Raises:
            ValueError: 无效的分析模式
        """
        if mode not in ("independent", "merged"):
            raise ValueError(f"无效的分析模式: {mode}，有效值为 'independent' 或 'merged'")
        if mode != self._analysis_mode:
            self._analysis_mode = mode
            self.mode_changed.emit(mode)
            logger.info(f"分析模式切换为: {mode}")

    def update_from_signal(self, n_channels: int, channel_names: list[str] | None = None) -> None:
        """根据信号数据更新通道信息

        Args:
            n_channels: 通道数
            channel_names: 通道名称列表
        """
        self._n_channels = n_channels
        if channel_names:
            self._channel_labels = list(channel_names)
        else:
            self._channel_labels = [f"通道 {i + 1}" for i in range(n_channels)]
        # 重置激活通道
        if self._active_channel >= n_channels:
            self._active_channel = 0
            self.active_channel_changed.emit(0)
