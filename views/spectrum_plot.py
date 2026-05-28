"""频谱图视图"""

import logging
from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QMenu
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction

logger = logging.getLogger(__name__)


class SpectrumPlot(QWidget):
    """FFT 频谱图

    Matplotlib FigureCanvasQTAgg 嵌入 PyQt6。
    支持右键菜单切换对数/线性坐标轴。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._signal_data = None
        self._use_log_x: bool = False
        self._use_log_y: bool = False

        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建 UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Matplotlib Figure
        self._figure = Figure(figsize=(8, 4), dpi=100, tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._canvas.customContextMenuRequested.connect(self._on_context_menu)

        self._axes = self._figure.add_subplot(111)
        self._axes.set_xlabel("频率 (Hz)")
        self._axes.set_ylabel("幅度")
        self._axes.grid(True, alpha=0.3)

        # 导航工具栏
        self._toolbar = NavigationToolbar2QT(self._canvas, self)

        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas)

    def plot_fft(self, signal_data, channel_idx: int = 0) -> None:
        """绘制 FFT 幅度谱

        Args:
            signal_data: SignalData 实例
            channel_idx: 通道索引
        """
        if signal_data is None:
            return

        self._signal_data = signal_data
        self._axes.clear()

        data = signal_data.get_channel(channel_idx)
        fs = signal_data.fs
        n = len(data)

        # 计算 FFT
        fft_vals = np.abs(np.fft.rfft(data))
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)

        # 过滤掉零频率附近的 DC 分量过高的问题
        if len(freqs) > 1:
            self._axes.plot(freqs[1:], fft_vals[1:], linewidth=0.8, color="#2ecc71")

        self._apply_scale()
        self._axes.set_xlabel("频率 (Hz)")
        self._axes.set_ylabel("幅度")
        self._axes.set_title(f"FFT 幅度谱 - {signal_data.channel_names[channel_idx]}")
        self._axes.grid(True, alpha=0.3)

        self._canvas.draw()

    def _apply_scale(self) -> None:
        """根据当前设置应用坐标轴缩放"""
        if self._use_log_x:
            self._axes.set_xscale("log")
        else:
            self._axes.set_xscale("linear")

        if self._use_log_y:
            self._axes.set_yscale("log")
        else:
            self._axes.set_yscale("linear")

    def set_scale(self, log_x: bool, log_y: bool) -> None:
        """设置坐标轴缩放模式

        Args:
            log_x: 是否 X 轴对数
            log_y: 是否 Y 轴对数
        """
        self._use_log_x = log_x
        self._use_log_y = log_y
        if self._signal_data is not None:
            self.plot_fft(self._signal_data, 0)

    def _on_context_menu(self, pos) -> None:
        """右键菜单：切换坐标轴缩放"""
        menu = QMenu(self)

        action_linear = QAction("线性坐标", self)
        action_linear.setCheckable(True)
        action_linear.setChecked(not self._use_log_x and not self._use_log_y)
        action_linear.triggered.connect(lambda: self.set_scale(False, False))

        action_semilog_x = QAction("半对数 X 轴", self)
        action_semilog_x.setCheckable(True)
        action_semilog_x.setChecked(self._use_log_x and not self._use_log_y)
        action_semilog_x.triggered.connect(lambda: self.set_scale(True, False))

        action_semilog_y = QAction("半对数 Y 轴", self)
        action_semilog_y.setCheckable(True)
        action_semilog_y.setChecked(not self._use_log_x and self._use_log_y)
        action_semilog_y.triggered.connect(lambda: self.set_scale(False, True))

        action_loglog = QAction("双对数坐标", self)
        action_loglog.setCheckable(True)
        action_loglog.setChecked(self._use_log_x and self._use_log_y)
        action_loglog.triggered.connect(lambda: self.set_scale(True, True))

        menu.addAction(action_linear)
        menu.addAction(action_semilog_x)
        menu.addAction(action_semilog_y)
        menu.addAction(action_loglog)

        menu.exec(self._canvas.mapToGlobal(pos))

    def clear(self) -> None:
        """清除图表"""
        self._axes.clear()
        self._canvas.draw()

    @property
    def figure(self) -> Figure:
        """获取 Matplotlib Figure"""
        return self._figure

    @property
    def canvas(self) -> FigureCanvasQTAgg:
        """获取 FigureCanvas"""
        return self._canvas
