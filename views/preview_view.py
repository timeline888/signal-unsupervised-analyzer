"""信号预览视图"""

from typing import Optional

from PyQt6.QtWidgets import (
    QWidget, QSplitter, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFrame,
    QDialog, QSpinBox, QDoubleSpinBox, QFormLayout,
    QCheckBox, QGroupBox, QScrollArea,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont

from views.time_domain_plot import TimeDomainPlot
from views.spectrum_plot import SpectrumPlot
from algorithms.feature_extractor import FEATURE_REGISTRY, DEFAULT_ENABLED_FEATURES


class PreprocessingSettingsDialog(QDialog):
    """预处理参数设置对话框"""

    def __init__(self, window_size: int = 1024, overlap_ratio: float = 0.5, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("预处理参数设置")
        self.setModal(True)
        self._setup_ui(window_size, overlap_ratio)

    def _setup_ui(self, window_size: int, overlap_ratio: float) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # 表单
        form = QFormLayout()
        form.setSpacing(8)

        self._win_spin = QSpinBox()
        self._win_spin.setMinimum(64)
        self._win_spin.setMaximum(8192)
        self._win_spin.setValue(window_size)
        self._win_spin.setSuffix(" 点")
        form.addRow("窗口大小:", self._win_spin)

        self._overlap_spin = QDoubleSpinBox()
        self._overlap_spin.setMinimum(0.0)
        self._overlap_spin.setMaximum(0.99)
        self._overlap_spin.setSingleStep(0.05)
        self._overlap_spin.setValue(overlap_ratio)
        self._overlap_spin.setSuffix(" %")
        self._overlap_spin.setDecimals(2)
        form.addRow("重叠率:", self._overlap_spin)

        layout.addLayout(form)

        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        ok_btn = QPushButton("确定")
        ok_btn.clicked.connect(self.accept)
        btn_layout.addWidget(ok_btn)

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        layout.addLayout(btn_layout)

    def get_values(self) -> tuple[int, float]:
        """获取用户输入的值"""
        return self._win_spin.value(), self._overlap_spin.value()


class FeatureSelectionDialog(QDialog):
    """特征指标选择对话框

    以 checkbox 列表展示所有可选特征，按时域/频域分组。
    """

    def __init__(self, enabled: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("特征指标选择")
        self.setModal(True)
        self.setMinimumSize(320, 480)
        self._checkboxes: dict[str, QCheckBox] = {}
        self._setup_ui(enabled)

    def _setup_ui(self, enabled: list[str]) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # 顶部：全选 / 取消全选
        top_bar = QHBoxLayout()
        self._select_all_btn = QPushButton("全选")
        self._select_all_btn.clicked.connect(lambda: self._toggle_all(True))
        self._deselect_all_btn = QPushButton("取消全选")
        self._deselect_all_btn.clicked.connect(lambda: self._toggle_all(False))
        top_bar.addWidget(self._select_all_btn)
        top_bar.addWidget(self._deselect_all_btn)
        top_bar.addStretch()
        layout.addLayout(top_bar)

        # 按类别分组
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(8)

        groups: dict[str, list[tuple[str, dict]]] = {}
        for key, meta in sorted(FEATURE_REGISTRY.items(), key=lambda x: x[1]["index"]):
            groups.setdefault(meta["category"], []).append((key, meta))

        for category, items in groups.items():
            grp = QGroupBox(category)
            grp_layout = QVBoxLayout(grp)
            grp_layout.setSpacing(2)
            for key, meta in items:
                cb = QCheckBox(meta["name"])
                cb.setChecked(key in enabled)
                cb.setToolTip(f"key: {key}")
                grp_layout.addWidget(cb)
                self._checkboxes[key] = cb
            container_layout.addWidget(grp)

        container_layout.addStretch()
        scroll.setWidget(container)
        layout.addWidget(scroll)

        # 底部统计标签
        self._count_label = QLabel()
        self._update_count()
        layout.addWidget(self._count_label)

        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        ok_btn = QPushButton("确定")
        ok_btn.clicked.connect(self.accept)
        btn_layout.addWidget(ok_btn)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

    def _toggle_all(self, checked: bool) -> None:
        for cb in self._checkboxes.values():
            cb.setChecked(checked)
        self._update_count()

    def _update_count(self) -> None:
        n = sum(1 for cb in self._checkboxes.values() if cb.isChecked())
        total = len(self._checkboxes)
        self._count_label.setText(f"已选 {n}/{total} 个特征")

    def get_enabled_features(self) -> list[str]:
        """获取用户选中的特征 key 列表"""
        return [k for k, cb in self._checkboxes.items() if cb.isChecked()]


class PreviewView(QWidget):
    """信号预览视图

    QSplitter 水平分割：
      左侧：时域波形图 (TimeDomainPlot)
      右侧：频谱图 (SpectrumPlot)

    顶部信息栏：显示信号基本信息 + 预处理参数
    """

    preprocessing_params_changed = pyqtSignal(int, float)  # window_size, overlap_ratio
    features_selection_changed = pyqtSignal(list)  # enabled feature keys

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._signal_data = None
        self._current_channel: int = 0
        self._window_size: int = 1024
        self._overlap_ratio: float = 0.5
        self._enabled_features: list[str] = DEFAULT_ENABLED_FEATURES
        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建 UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(0)

        # 顶部信息栏
        self._info_bar = self._create_info_bar()
        layout.addWidget(self._info_bar)

        # 水平分割器
        self._splitter = QSplitter(Qt.Orientation.Horizontal)

        # 左侧：时域图
        self._time_plot = TimeDomainPlot()
        self._splitter.addWidget(self._time_plot)

        # 右侧：频谱图
        self._spectrum_plot = SpectrumPlot()
        self._splitter.addWidget(self._spectrum_plot)

        # 默认等分
        self._splitter.setSizes([500, 500])

        layout.addWidget(self._splitter, 1)

    def _create_info_bar(self) -> QFrame:
        """创建顶部信息栏"""
        bar = QFrame()
        bar.setFrameStyle(QFrame.Shape.StyledPanel)
        bar.setMaximumHeight(80)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(16)

        # 文件信息
        self._file_label = QLabel("文件: -")
        self._ch_label = QLabel("通道: -")
        self._fs_label = QLabel("采样率: -")
        self._dur_label = QLabel("时长: -")

        layout.addWidget(self._file_label)
        layout.addWidget(self._ch_label)
        layout.addWidget(self._fs_label)
        layout.addWidget(self._dur_label)

        layout.addSpacing(32)

        # 预处理参数
        layout.addWidget(QLabel("|"))

        self._win_label = QLabel("窗口: -")
        self._overlap_label = QLabel("重叠: -")
        self._step_label = QLabel("步长: -")

        layout.addWidget(self._win_label)
        layout.addWidget(self._overlap_label)
        layout.addWidget(self._step_label)

        layout.addStretch()

        # 编辑参数按钮
        self._edit_btn = QPushButton("编辑参数")
        self._edit_btn.setMaximumHeight(32)
        self._edit_btn.clicked.connect(self._on_edit_params)
        layout.addWidget(self._edit_btn)

        # 特征选择按钮
        self._feat_btn = QPushButton("特征选择")
        self._feat_btn.setMaximumHeight(32)
        self._feat_btn.clicked.connect(self._on_select_features)
        layout.addWidget(self._feat_btn)

        return bar

    def _on_edit_params(self) -> None:
        """编辑预处理参数"""
        dialog = PreprocessingSettingsDialog(
            self._window_size, self._overlap_ratio, self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            window_size, overlap_ratio = dialog.get_values()
            self._window_size = window_size
            self._overlap_ratio = overlap_ratio
            self.update_info(
                self._file_label.text().replace("文件: ", ""),
                int(self._ch_label.text().replace("通道: ", "")),
                float(self._fs_label.text().replace("采样率: ", "").replace(" Hz", "")),
                float(self._dur_label.text().replace("时长: ", "").replace(" s", "")),
                window_size,
                overlap_ratio,
            )
            self.preprocessing_params_changed.emit(window_size, overlap_ratio)

    def _on_select_features(self) -> None:
        """打开特征选择对话框"""
        dialog = FeatureSelectionDialog(self._enabled_features, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._enabled_features = dialog.get_enabled_features()
            self.features_selection_changed.emit(self._enabled_features)

    @property
    def enabled_features(self) -> list[str]:
        """当前启用的特征 key 列表"""
        return list(self._enabled_features)

    def set_enabled_features(self, keys: list[str]) -> None:
        """设置启用的特征列表（外部调用，不触发信号）"""
        valid = [k for k in keys if k in FEATURE_REGISTRY]
        self._enabled_features = valid if valid else DEFAULT_ENABLED_FEATURES

    def update_info(self, filename: str, n_channels: int,
                   fs: float, duration: float,
                   window_size: int = 1024, overlap_ratio: float = 0.5) -> None:
        """更新信息栏"""
        self._file_label.setText(f"文件: {filename}")
        self._ch_label.setText(f"通道: {n_channels}")
        self._fs_label.setText(f"采样率: {fs:.0f} Hz")
        self._dur_label.setText(f"时长: {duration:.3f} s")

        self._window_size = window_size
        self._overlap_ratio = overlap_ratio
        self._win_label.setText(f"窗口: {window_size} 点")
        self._overlap_label.setText(f"重叠: {overlap_ratio:.0%}")
        step = int(window_size * (1 - overlap_ratio))
        self._step_label.setText(f"步长: {step} 点")

    def set_signal(self, signal_data, channel_idx: int = 0) -> None:
        """设置要预览的信号数据并刷新图表

        Args:
            signal_data: SignalData 实例
            channel_idx: 要显示的通道索引
        """
        self._signal_data = signal_data
        self._current_channel = channel_idx

        if signal_data is None:
            return

        # 更新时域图
        self._time_plot.plot(signal_data, channel_idx)

        # 更新频谱图
        self._spectrum_plot.plot_fft(signal_data, channel_idx)

    def add_anomaly_regions(self, intervals: list) -> None:
        """在时域图上标注异常区间

        Args:
            intervals: 异常区间列表，每项为 (start, end) 秒
        """
        self._time_plot.add_anomaly_regions(intervals, self._current_channel)

    def clear_anomaly_regions(self) -> None:
        """清除时域图上的异常区域标注（保留波形）"""
        self._time_plot.clear_anomaly_regions()

    def clear(self) -> None:
        """清除所有图表"""
        self._time_plot.clear()
        self._spectrum_plot.clear()

    @property
    def time_plot(self) -> TimeDomainPlot:
        """获取时域图组件"""
        return self._time_plot

    @property
    def spectrum_plot(self) -> SpectrumPlot:
        """获取频谱图组件"""
        return self._spectrum_plot
