"""异常检测结果视图"""

from typing import Any

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QHeaderView, QLabel, QFrame, QGridLayout, QSplitter,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QColor


class StatCard(QFrame):
    """统计卡片组件"""

    def __init__(self, title: str, value: str = "--", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("stat_card")
        self.setMinimumSize(140, 80)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)

        title_label = QLabel(title)
        title_label.setObjectName("stat_title")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._value_label = QLabel(str(value))
        self._value_label.setObjectName("stat_value")
        self._value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(title_label)
        layout.addWidget(self._value_label, stretch=1)

    def set_value(self, value: Any) -> None:
        """设置显示值"""
        self._value_label.setText(str(value))


class ResultView(QWidget):
    """异常检测结果视图

    QTableWidget 异常列表 + 统计卡片行。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建 UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # 标题
        title = QLabel("🔍 异常检测结果")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        # 统计卡片行
        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(12)

        self._card_total = StatCard("总样本数", "--")
        self._card_anomaly = StatCard("异常点数", "--")
        self._card_ratio = StatCard("异常比例", "--")
        self._card_algorithm = StatCard("检测算法", "--")

        for card in [self._card_total, self._card_anomaly, self._card_ratio, self._card_algorithm]:
            cards_layout.addWidget(card)
        cards_layout.addStretch()

        layout.addLayout(cards_layout)

        # 异常列表表格
        self._table = QTableWidget()
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        # 表头
        self._table.setColumnCount(5)
        self._table.setHorizontalHeaderLabels(["序号", "时间 (s)", "通道", "异常分数", "置信度"])

        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)

        layout.addWidget(self._table)

    def update_results(self, result_dict: dict) -> None:
        """更新检测结果显示

        Args:
            result_dict: 结果字典，包含:
                - labels: 异常标签数组
                - scores: 异常分数数组
                - algorithm: 算法名称
                - time_axis: 时间轴
                - channel_names: 通道名列表
                - channel_idx: 通道索引
        """
        labels: np.ndarray = result_dict.get("labels", np.array([]))
        scores: np.ndarray = result_dict.get("scores", np.array([]))
        algorithm: str = result_dict.get("algorithm", "--")
        time_axis: np.ndarray = result_dict.get("time_axis", np.array([]))
        channel_names: list[str] = result_dict.get("channel_names", [])
        channel_idx: int = result_dict.get("channel_idx", 0)

        n_total = len(labels)
        n_anomaly = int(np.sum(labels == 1))
        ratio = f"{n_anomaly / n_total * 100:.2f}%" if n_total > 0 else "--"

        ch_name = channel_names[channel_idx] if channel_idx < len(channel_names) else f"通道 {channel_idx + 1}"

        # 更新统计卡片
        self._card_total.set_value(f"{n_total:,}")
        self._card_anomaly.set_value(str(n_anomaly))
        self._card_ratio.set_value(ratio)
        self._card_algorithm.set_value(algorithm)

        # 更新表格
        anomaly_indices = np.where(labels == 1)[0]
        self._table.setRowCount(len(anomaly_indices))

        for row, idx in enumerate(anomaly_indices[:1000]):  # 最多显示 1000 条
            # 序号
            self._table.setItem(row, 0, QTableWidgetItem(str(row + 1)))

            # 时间
            time_val = time_axis[idx] if len(time_axis) > idx else idx
            self._table.setItem(row, 1, QTableWidgetItem(f"{time_val:.6f}"))

            # 通道
            self._table.setItem(row, 2, QTableWidgetItem(ch_name))

            # 异常分数
            score_val = scores[idx] if len(scores) > idx else 0.0
            score_item = QTableWidgetItem(f"{score_val:.4f}")
            if score_val > 0.7:
                score_item.setForeground(QColor("#e74c3c"))
            elif score_val > 0.4:
                score_item.setForeground(QColor("#f39c12"))
            self._table.setItem(row, 3, score_item)

            # 置信度
            conf = min(score_val * 100, 99.9) if isinstance(score_val, (int, float)) else 0.0
            self._table.setItem(row, 4, QTableWidgetItem(f"{conf:.1f}%"))

    def clear(self) -> None:
        """清除结果"""
        self._table.setRowCount(0)
        self._card_total.set_value("--")
        self._card_anomaly.set_value("--")
        self._card_ratio.set_value("--")
        self._card_algorithm.set_value("--")
