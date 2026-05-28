"""信号导入视图"""

import os
from typing import Optional

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QListWidget,
    QListWidgetItem, QComboBox, QLabel, QFileDialog, QGroupBox,
    QMessageBox,
)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QFont

from utils.constants import FILE_FILTERS


class ImportView(QWidget):
    """信号文件导入视图

    信号:
        files_added(list): 文件添加成功时发射，参数为文件路径列表
        channel_changed(int): 通道选择变更时发射
        import_requested(str): 请求导入文件时发射
    """

    files_added = pyqtSignal(list)
    channel_changed = pyqtSignal(int)
    import_requested = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._file_paths: list[str] = []
        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建 UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # 标题
        title = QLabel("📁 信号数据导入")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        # 说明文字
        desc = QLabel("支持 .mat、.csv、.txt、.wav、.parquet 格式。可选择单个文件或批量导入。")
        desc.setStyleSheet("color: #666;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # 按钮行
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(8)

        self._btn_single = QPushButton("选择文件")
        self._btn_single.setToolTip("选择单个信号文件进行导入")
        self._btn_single.setCursor(Qt.CursorShape.PointingHandCursor)

        self._btn_batch = QPushButton("批量导入")
        self._btn_batch.setToolTip("选择多个信号文件批量导入")
        self._btn_batch.setCursor(Qt.CursorShape.PointingHandCursor)

        self._btn_clear = QPushButton("清空列表")
        self._btn_clear.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        self._btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)

        btn_layout.addWidget(self._btn_single)
        btn_layout.addWidget(self._btn_batch)
        btn_layout.addWidget(self._btn_clear)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # 文件列表
        file_group = QGroupBox("已选文件")
        file_layout = QVBoxLayout(file_group)

        self._file_list = QListWidget()
        self._file_list.setAlternatingRowColors(True)
        self._file_list.setMinimumHeight(150)
        file_layout.addWidget(self._file_list)

        layout.addWidget(file_group)

        # 通道选择
        ch_layout = QHBoxLayout()
        ch_layout.setSpacing(8)
        ch_label = QLabel("通道选择:")
        self._channel_combo = QComboBox()
        self._channel_combo.setMinimumWidth(200)
        self._channel_combo.setEnabled(False)
        ch_layout.addWidget(ch_label)
        ch_layout.addWidget(self._channel_combo)
        ch_layout.addStretch()
        layout.addLayout(ch_layout)

        # 底部弹性空间
        layout.addStretch()

        # 连接信号
        self._btn_single.clicked.connect(self._on_select_single)
        self._btn_batch.clicked.connect(self._on_select_batch)
        self._btn_clear.clicked.connect(self._on_clear)
        self._channel_combo.currentIndexChanged.connect(self._on_channel_changed)

    def _on_select_single(self) -> None:
        """选择单个文件"""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "选择信号文件", "", FILE_FILTERS
        )
        if filepath:
            self.add_file(filepath)
            self.import_requested.emit(filepath)

    def _on_select_batch(self) -> None:
        """批量选择文件"""
        filepaths, _ = QFileDialog.getOpenFileNames(
            self, "批量选择信号文件", "", FILE_FILTERS
        )
        if filepaths:
            for fp in filepaths:
                self.add_file(fp, emit=False)
            self.files_added.emit(list(filepaths))

    def _on_clear(self) -> None:
        """清空文件列表"""
        self._file_paths.clear()
        self._file_list.clear()
        self._channel_combo.clear()
        self._channel_combo.setEnabled(False)

    def _on_channel_changed(self, index: int) -> None:
        """通道选择变更"""
        if index >= 0:
            self.channel_changed.emit(index)

    def add_file(self, filepath: str, emit: bool = True) -> None:
        """添加文件到列表

        Args:
            filepath: 文件路径
            emit: 是否发射 files_added 信号
        """
        if filepath in self._file_paths:
            return

        self._file_paths.append(filepath)

        filename = os.path.basename(filepath)
        item = QListWidgetItem(f"  {filename}")
        item.setToolTip(filepath)
        self._file_list.addItem(item)

        # 启用通道选择器
        # 注意：不在添加文件时启用，等数据加载完成后再启用
        # self._channel_combo.setEnabled(True)  # 移到 import_files 完成后
        # 不再添加默认选项，等数据加载完成后再更新通道列表
        # self._channel_combo.clear()
        # self._channel_combo.addItem("通道 1 (默认)", 0)

        if emit:
            self.files_added.emit([filepath])

    def update_channel_list(self, channel_names: list[str]) -> None:
        """更新通道选择下拉框

        Args:
            channel_names: 通道名称列表
        """
        current = self._channel_combo.currentData()
        self._channel_combo.clear()
        for i, name in enumerate(channel_names):
            self._channel_combo.addItem(name, i)
        if current is not None and current < len(channel_names):
            self._channel_combo.setCurrentIndex(current)

    def get_selected_channel(self) -> int:
        """获取当前选中的通道索引"""
        return self._channel_combo.currentData() or 0

    def set_channel_combo_enabled(self, enabled: bool) -> None:
        """设置通道选择框的启用状态

        Args:
            enabled: True 表示启用，False 表示禁用
        """
        self._channel_combo.setEnabled(enabled)

    @property
    def file_count(self) -> int:
        """已选文件数"""
        return len(self._file_paths)

    @property
    def file_paths(self) -> list[str]:
        """已选文件路径列表"""
        return list(self._file_paths)
