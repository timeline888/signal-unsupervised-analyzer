"""时域波形图视图"""

import logging
from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.patches import Rectangle

from PyQt6.QtWidgets import QWidget, QVBoxLayout

from utils.constants import CLUSTER_COLORS

logger = logging.getLogger(__name__)


class TimeDomainPlot(QWidget):
    """时域波形图

    Matplotlib FigureCanvasQTAgg 嵌入 PyQt6。
    大数据量 (>50000 点) 时自动降采样渲染。
    支持 NavigationToolbar2QT 缩放/平移。

    Attributes:
        max_display_points: 超过此数值自动降采样，默认 50000
    """

    max_display_points: int = 50000

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._signal_data = None
        self._current_channel: int = 0
        self._anomaly_intervals: list[tuple[float, float]] = []
        self._anomaly_color: str = "#ff4444"
        self._anomaly_alpha: float = 0.3
        # 追踪已添加的 axvspan 补丁，避免多次调用累积
        self._anomaly_patches: list[Rectangle] = []

        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建 UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Matplotlib Figure
        self._figure = Figure(figsize=(8, 4), dpi=100, tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._axes = self._figure.add_subplot(111)
        self._axes.set_xlabel("时间 (s)")
        self._axes.set_ylabel("幅值")
        self._axes.grid(True, alpha=0.3)

        # 导航工具栏
        self._toolbar = NavigationToolbar2QT(self._canvas, self)

        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas)

    def plot(self, signal_data, channel_idx: int = 0) -> None:
        """绘制时域波形

        Args:
            signal_data: SignalData 实例
            channel_idx: 通道索引
        """
        if signal_data is None:
            return

        self._signal_data = signal_data
        self._current_channel = channel_idx
        # ★ 核心修复：加载新数据时清除旧异常区间，避免跨数据残留
        self._anomaly_intervals.clear()
        self._remove_anomaly_patches()
        self._axes.clear()

        data = signal_data.get_channel(channel_idx)
        time = signal_data.time_axis
        n_samples = len(data)

        # 大数据量降采样（先移动平均抗混叠，再步进采样）
        if n_samples > self.max_display_points:
            step = max(1, n_samples // self.max_display_points)
            # 移动平均窗口（步进大小的 1/2，减少锯齿）
            window = max(2, step // 2)
            kernel = np.ones(window) / window
            data_smooth = np.convolve(data, kernel, mode='same')
            time_smooth = time  # 时间轴保持不变（降采样后步进采样）
            data = data_smooth[::step]
            time = time_smooth[::step]
            logger.debug(f"时域图降采样: {n_samples} → {len(data)} 点 (step={step}, window={window})")

        self._axes.plot(time, data, linewidth=0.8, color="#4a90d9",
                        label=signal_data.channel_names[channel_idx])

        # ★ 不再在 plot() 中调用 _redraw_anomalies()
        # 异常区间只能通过 add_anomaly_regions() 添加，
        # 避免旧检测结果在新数据加载后残留

        # 锁定 Y 轴范围（基于原始数据，防止任何标注干扰 autoscale）
        self._relock_ylim()

        self._axes.set_xlabel("时间 (s)")
        self._axes.set_ylabel("幅值")
        self._axes.set_title(f"时域波形 - {signal_data.channel_names[channel_idx]}")
        self._axes.grid(True, alpha=0.3)
        self._axes.legend(loc="upper right", fontsize=9)

        # padding 给顶部留足标注空间
        top_padding = self._calc_top_padding()
        if top_padding > 0:
            ylo, yhi = self._axes.get_ylim()
            self._axes.set_ylim(ylo, yhi + top_padding)

        self._canvas.draw_idle()

    def add_anomaly_regions(self, intervals: list[tuple[float, float]],
                            channel_idx: int = 0) -> None:
        """添加异常区域标注

        每次调用会先清理旧标注，避免累积叠加。

        Args:
            intervals: 异常区间列表 [(start_sec, end_sec), ...]
            channel_idx: 通道索引
        """
        self._anomaly_intervals = list(intervals)
        if self._signal_data is not None and channel_idx == self._current_channel:
            # 先清理旧补丁
            self._remove_anomaly_patches()
            # 重新标注
            self._redraw_anomalies()
            # 重新锁定 Y 轴，防止 axvspan 标注触发 autoscale 撑歪 Y 轴
            self._relock_ylim()
            # 顶部留标注空间
            top_padding = self._calc_top_padding()
            if top_padding > 0:
                ylo, yhi = self._axes.get_ylim()
                self._axes.set_ylim(ylo, yhi + top_padding)
            self._canvas.draw_idle()

    def _remove_anomaly_patches(self) -> None:
        """移除所有旧的 axvspan 补丁"""
        for patch in self._anomaly_patches:
            try:
                patch.remove()
            except ValueError:
                pass  # 补丁可能已被 _axes.clear() 移除
        self._anomaly_patches.clear()

    def _relock_ylim(self) -> None:
        """重新锁定 Y 轴范围（基于原始数据，防止标注干扰）"""
        if self._signal_data is None:
            return
        raw_data = self._signal_data.get_channel(self._current_channel)
        if len(raw_data) > 0:
            y_min, y_max = float(np.min(raw_data)), float(np.max(raw_data))
            y_span = y_max - y_min
            margin = y_span * 0.05 if y_span > 0 else abs(y_max) * 0.05
            self._axes.set_ylim(y_min - margin, y_max + margin)

    def _calc_top_padding(self) -> float:
        """如果有异常区域需要标注，计算顶部留白"""
        if not self._anomaly_intervals:
            return 0.0
        if self._signal_data is None:
            return 0.0
        raw_data = self._signal_data.get_channel(self._current_channel)
        if len(raw_data) == 0:
            return 0.0
        y_max = float(np.max(raw_data))
        y_min = float(np.min(raw_data))
        y_span = y_max - y_min
        if y_span <= 0:
            y_span = abs(y_max) if abs(y_max) > 0 else 1.0
        return y_span * 0.15  # 顶部额外 15% 留白给异常区标注

    def _redraw_anomalies(self) -> None:
        """在当前轴上重绘异常区域（不清除已有波形）"""
        for start, end in self._anomaly_intervals:
            patch = self._axes.axvspan(
                start, end,
                alpha=self._anomaly_alpha,
                color=self._anomaly_color,
            )
            self._anomaly_patches.append(patch)

    def clear_anomaly_regions(self) -> None:
        """仅清除异常区域标注（保留波形）"""
        self._anomaly_intervals.clear()
        self._remove_anomaly_patches()
        # 恢复 Y 轴（去掉异常标注的留白）
        self._relock_ylim()
        self._canvas.draw_idle()

    def clear(self) -> None:
        """清除图表"""
        self._axes.clear()
        self._anomaly_intervals.clear()
        self._anomaly_patches.clear()
        self._canvas.draw_idle()

    @property
    def figure(self) -> Figure:
        """获取 Matplotlib Figure"""
        return self._figure

    @property
    def canvas(self) -> FigureCanvasQTAgg:
        """获取 FigureCanvas"""
        return self._canvas
