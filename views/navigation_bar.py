"""左侧导航栏视图"""

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QPushButton, QButtonGroup
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QIcon, QFont

from utils.constants import NAV_ITEMS
from utils.i18n import _


class NavigationBar(QWidget):
    """左侧导航栏，包含 5 个图标按钮

    信号:
        page_changed(int): 当前选中的页面索引
    """

    page_changed = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._buttons: list[QPushButton] = []
        self._button_group = QButtonGroup(self)
        self._button_group.setExclusive(True)

        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建导航栏 UI"""
        self.setObjectName("navigation_bar")
        self.setStyleSheet("""
            #navigation_bar {
                background-color: #2c3e50;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(4)

        # 顶部留白
        layout.addSpacing(12)

        for idx, item in enumerate(NAV_ITEMS):
            btn = QPushButton()
            btn.setText(item["label"])
            btn.setToolTip(item["tooltip"])
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedSize(52, 52)

            # 按钮样式
            btn.setStyleSheet("""
                QPushButton {
                    background-color: transparent;
                    color: #bdc3c7;
                    border: none;
                    border-radius: 6px;
                    font-size: 10px;
                    padding: 4px;
                    text-align: center;
                }
                QPushButton:hover {
                    background-color: #34495e;
                    color: #ecf0f1;
                }
                QPushButton:checked {
                    background-color: #4a90d9;
                    color: white;
                }
            """)

            btn.clicked.connect(lambda checked, i=idx: self._on_button_clicked(i))

            self._buttons.append(btn)
            self._button_group.addButton(btn, idx)
            layout.addWidget(btn, alignment=Qt.AlignmentFlag.AlignHCenter)

        # 底部弹性空间
        layout.addStretch()

        # 默认选中第一项
        if self._buttons:
            self._buttons[0].setChecked(True)

    def _on_button_clicked(self, index: int) -> None:
        """按钮点击处理"""
        self.page_changed.emit(index)

    def set_current_index(self, index: int) -> None:
        """设置当前选中的页面索引（同时高亮按钮 + 发出页面切换信号）

        Args:
            index: 页面索引 (0-4)
        """
        if 0 <= index < len(self._buttons):
            self._buttons[index].setChecked(True)
            self.page_changed.emit(index)  # 通知 MainWindow 切换 stacked widget

    def retranslate_ui(self) -> None:
        """刷新所有按钮文本（语言切换时调用）"""
        for idx, item in enumerate(NAV_ITEMS):
            if idx < len(self._buttons):
                self._buttons[idx].setText(_(item["label"]))
