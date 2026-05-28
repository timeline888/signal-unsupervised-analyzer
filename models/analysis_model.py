"""分析结果数据模型"""

import logging
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

logger = logging.getLogger(__name__)


class AnalysisModel(QObject):
    """分析结果数据模型

    管理信号数据、检测结果和聚类结果。

    信号:
        changed: 数据变更时发射
    """

    changed = pyqtSignal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._signals: dict[str, Any] = {}           # {signal_id: SignalData}
        self._signal_order: list[str] = []            # 保持插入顺序
        self._detection_results: dict[str, dict] = {}   # {signal_id: {channel_idx: result}}
        self._clustering_results: dict[str, dict] = {}  # {signal_id: result}
        self._analysis_mode: str = "independent"        # 'independent' | 'merged'
        self._granularity: str = "point"                # 'point' | 'segment'

    # ---- 属性 ----

    @property
    def signals(self) -> list:
        """信号列表（保持插入顺序）"""
        return [self._signals[sid] for sid in self._signal_order]

    @property
    def detection_results(self) -> dict:
        """检测结果"""
        return self._detection_results

    @property
    def clustering_results(self) -> dict:
        """聚类结果"""
        return self._clustering_results

    @property
    def analysis_mode(self) -> str:
        """分析模式"""
        return self._analysis_mode

    @analysis_mode.setter
    def analysis_mode(self, value: str) -> None:
        if value not in ("independent", "merged"):
            raise ValueError(f"无效的分析模式: {value}")
        self._analysis_mode = value
        self.changed.emit()

    @property
    def granularity(self) -> str:
        """分析粒度"""
        return self._granularity

    @granularity.setter
    def granularity(self, value: str) -> None:
        if value not in ("point", "segment"):
            raise ValueError(f"无效的粒度: {value}")
        self._granularity = value
        self.changed.emit()

    # ---- 方法 ----

    def add_signal(self, signal_data: Any, signal_id: str | None = None) -> str:
        """添加信号数据

        Args:
            signal_data: SignalData 实例
            signal_id: 信号标识符，默认使用信号源文件名

        Returns:
            分配的 signal_id
        """
        if signal_id is None:
            signal_id = signal_data.metadata.get("source", f"signal_{len(self._signal_order) + 1}")

        self._signals[signal_id] = signal_data
        self._signal_order.append(signal_id)
        self._detection_results.setdefault(signal_id, {})
        self._clustering_results.setdefault(signal_id, {})
        self.changed.emit()
        logger.info(f"添加信号: {signal_id}")
        return signal_id

    def remove_signal(self, signal_id: str) -> None:
        """移除信号

        Args:
            signal_id: 信号标识符
        """
        self._signals.pop(signal_id, None)
        if signal_id in self._signal_order:
            self._signal_order.remove(signal_id)
        self._detection_results.pop(signal_id, None)
        self._clustering_results.pop(signal_id, None)
        self.changed.emit()
        logger.info(f"移除信号: {signal_id}")

    def set_detection_result(
        self,
        signal_id: str,
        channel_idx: int,
        result: dict,
    ) -> None:
        """设置异常检测结果

        Args:
            signal_id: 信号标识符
            channel_idx: 通道索引
            result: 结果字典，包含 labels, scores, algorithm 等
        """
        if signal_id not in self._detection_results:
            self._detection_results[signal_id] = {}
        self._detection_results[signal_id][channel_idx] = result
        self.changed.emit()

    def set_clustering_result(self, signal_id: str, result: dict) -> None:
        """设置聚类结果

        Args:
            signal_id: 信号标识符
            result: 结果字典，包含 labels, n_clusters 等
        """
        self._clustering_results[signal_id] = result
        self.changed.emit()

    def get_anomaly_indices(self, signal_id: str, channel_idx: int = 0) -> np.ndarray | None:
        """获取异常点索引

        Args:
            signal_id: 信号标识符
            channel_idx: 通道索引

        Returns:
            异常点索引数组，无结果则返回 None
        """
        ch_results = self._detection_results.get(signal_id, {}).get(channel_idx)
        if ch_results is None:
            return None
        labels = ch_results.get("labels")
        if labels is None:
            return None
        return np.where(labels == 1)[0]

    def get_anomaly_scores(self, signal_id: str, channel_idx: int = 0) -> np.ndarray | None:
        """获取异常分数

        Args:
            signal_id: 信号标识符
            channel_idx: 通道索引

        Returns:
            异常分数数组
        """
        ch_results = self._detection_results.get(signal_id, {}).get(channel_idx)
        if ch_results is None:
            return None
        return ch_results.get("scores")

    def clear(self) -> None:
        """清除所有数据"""
        self._signals.clear()
        self._signal_order.clear()
        self._detection_results.clear()
        self._clustering_results.clear()
        self.changed.emit()
        logger.info("分析模型已清除")

    def get_signal_by_id(self, signal_id: str) -> Any | None:
        """通过 signal_id 获取 SignalData 实例（O(1)）

        Args:
            signal_id: 信号标识符

        Returns:
            SignalData 实例或 None
        """
        return self._signals.get(signal_id)
