"""底部状态栏视图"""

from PyQt6.QtWidgets import QStatusBar, QLabel, QProgressBar, QWidget, QHBoxLayout
from PyQt6.QtCore import Qt


class StatusBarWidget(QStatusBar):
    """自定义状态栏：消息标签 + 进度条"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # 消息标签
        self._message_label = QLabel("就绪")
        self._message_label.setMinimumWidth(200)

        # 进度条
        self._progress_bar = QProgressBar()
        self._progress_bar.setFixedWidth(200)
        self._progress_bar.setFixedHeight(16)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        self._progress_bar.setTextVisible(True)

        # 添加到状态栏
        self.addWidget(self._message_label, stretch=1)
        self.addPermanentWidget(self._progress_bar)

    def show_message(self, message: str, timeout: int = 0) -> None:
        """显示消息

        Args:
            message: 消息文本
            timeout: 保留参数（为了兼容性），当前实现不使用timeout
        """
        self._message_label.setText(message)

    def set_progress(self, value: int | None) -> None:
        """设置进度条

        Args:
            value: 进度值 (0-100)，None 表示隐藏
        """
        if value is None:
            self._progress_bar.setVisible(False)
        else:
            self._progress_bar.setVisible(True)
            self._progress_bar.setValue(max(0, min(100, value)))

    def set_progress_range(self, minimum: int, maximum: int) -> None:
        """设置进度条范围

        Args:
            minimum: 最小值
            maximum: 最大值
        """
        self._progress_bar.setRange(minimum, maximum)

    @property
    def message(self) -> str:
        """获取当前消息"""
        return self._message_label.text()
