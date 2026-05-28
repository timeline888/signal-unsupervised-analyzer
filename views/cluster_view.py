"""聚类分析可视化视图"""

import logging
from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLabel, QFrame,
)
from PyQt6.QtCore import pyqtSignal

from utils.constants import CLUSTER_COLORS

logger = logging.getLogger(__name__)


class ClusterView(QWidget):
    """聚类分析可视化视图

    使用 PCA 或 t-SNE 降维后绘制散点图，按聚类标签着色。
    """

    method_changed = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._features: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        self._reduction_method: str = "pca"
        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建 UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # 控制栏
        ctrl_layout = QHBoxLayout()
        ctrl_layout.setSpacing(8)

        method_label = QLabel("降维方法:")
        self._method_combo = QComboBox()
        self._method_combo.addItem("PCA", "pca")
        self._method_combo.addItem("t-SNE", "tsne")
        self._method_combo.currentIndexChanged.connect(self._on_method_changed)

        ctrl_layout.addWidget(method_label)
        ctrl_layout.addWidget(self._method_combo)
        ctrl_layout.addStretch()

        layout.addLayout(ctrl_layout)

        # Matplotlib Figure
        self._figure = Figure(figsize=(8, 6), dpi=100, tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._axes = self._figure.add_subplot(111)

        # 导航工具栏
        self._toolbar = NavigationToolbar2QT(self._canvas, self)

        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas)

    def _on_method_changed(self) -> None:
        """降维方法切换"""
        self._reduction_method = self._method_combo.currentData()
        self.method_changed.emit(self._reduction_method)
        if self._features is not None:
            self.plot(self._features, self._labels)

    def plot(self, features: np.ndarray, labels: np.ndarray | None = None) -> None:
        """绘制降维散点图

        Args:
            features: 特征矩阵 (n_samples, n_features)
            labels: 聚类标签数组，None 表示仅有特征
        """
        self._features = features
        self._labels = labels
        self._axes.clear()

        if features is None or features.shape[0] < 2:
            self._axes.text(0.5, 0.5, "数据不足", ha="center", va="center",
                            transform=self._axes.transAxes, fontsize=14)
            self._canvas.draw()
            return

        # 降维
        reduced = self._reduce(features)

        # 绘制
        if labels is not None:
            unique_labels = sorted(set(labels))
            for i, lbl in enumerate(unique_labels):
                mask = labels == lbl
                color = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
                label_name = f"噪声 ({np.sum(mask)} 点)" if lbl == -1 else f"簇 {lbl} ({np.sum(mask)} 点)"
                marker = "x" if lbl == -1 else "o"
                self._axes.scatter(
                    reduced[mask, 0], reduced[mask, 1],
                    c=color, label=label_name, marker=marker,
                    alpha=0.7, s=20,
                )
            self._axes.legend(loc="upper right", fontsize=8, framealpha=0.9, 
                            title="聚类结果", title_fontsize=9)
        else:
            self._axes.scatter(reduced[:, 0], reduced[:, 1], c="#4a90d9", alpha=0.7, s=20)

        self._axes.set_xlabel(f"{self._reduction_method.upper()} 成分 1")
        self._axes.set_ylabel(f"{self._reduction_method.upper()} 成分 2")
        self._axes.set_title(f"聚类可视化 ({self._reduction_method.upper()})")
        self._axes.grid(True, alpha=0.3)

        # 自动聚焦：排除离群极值，避免单个远点把坐标轴撑大
        self._auto_focus(reduced)

        self._canvas.draw()

    def _auto_focus(self, reduced: np.ndarray) -> None:
        """自动调整坐标轴范围，聚焦主要数据区域

        使用 IQR 方法排除离群点，用非离群点的范围加 5% 边距设置坐标轴限制。
        所有点仍会被绘制，只是视图会聚焦在主要数据区域。
        """
        if reduced.shape[0] < 10:
            return  # 数据太少，不处理

        def _non_outlier_bounds(vals: np.ndarray) -> tuple[float, float] | None:
            q1, q3 = np.percentile(vals, [25, 75])
            iqr = q3 - q1
            if iqr == 0:
                return None
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr
            valid = vals[(vals >= lo) & (vals <= hi)]
            if len(valid) < 3:
                return None
            return float(valid.min()), float(valid.max())

        x_bounds = _non_outlier_bounds(reduced[:, 0])
        y_bounds = _non_outlier_bounds(reduced[:, 1])

        if x_bounds is not None:
            margin_x = (x_bounds[1] - x_bounds[0]) * 0.05
            self._axes.set_xlim(x_bounds[0] - margin_x, x_bounds[1] + margin_x)
        if y_bounds is not None:
            margin_y = (y_bounds[1] - y_bounds[0]) * 0.05
            self._axes.set_ylim(y_bounds[0] - margin_y, y_bounds[1] + margin_y)

    def _reduce(self, features: np.ndarray) -> np.ndarray:
        """执行降维

        Args:
            features: 特征矩阵

        Returns:
            2D 降维结果
        """
        n_samples = features.shape[0]

        if n_samples < 2:
            return np.zeros((n_samples, 2))

        if self._reduction_method == "tsne":
            try:
                from sklearn.manifold import TSNE
                # t-SNE 需要足够的样本
                perplexity = min(30, max(5, n_samples // 3))
                reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
                return reducer.fit_transform(features)
            except Exception as e:
                logger.warning(f"t-SNE 降维失败: {e}，回退到 PCA")

        # PCA
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2, random_state=42)
        return reducer.fit_transform(features)

    def plot_pca(self, features: np.ndarray, labels: np.ndarray | None = None) -> None:
        """使用 PCA 降维绘制

        Args:
            features: 特征矩阵
            labels: 聚类标签
        """
        self._reduction_method = "pca"
        self._method_combo.setCurrentIndex(0)
        self.plot(features, labels)

    def plot_tsne(self, features: np.ndarray, labels: np.ndarray | None = None) -> None:
        """使用 t-SNE 降维绘制

        Args:
            features: 特征矩阵
            labels: 聚类标签
        """
        self._reduction_method = "tsne"
        self._method_combo.setCurrentIndex(1)
        self.plot(features, labels)

    def clear(self) -> None:
        """清除图表"""
        self._axes.clear()
        self._canvas.draw()

    @property
    def figure(self) -> Figure:
        """获取 Figure"""
        return self._figure
