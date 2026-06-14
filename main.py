"""应用程序入口"""

import sys
import os

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ---- Matplotlib 中文字体配置（必须在导入 pyplot / Figure 之前）----
import matplotlib as mpl
mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
mpl.rcParams["axes.unicode_minus"] = False  # 解决负号显示为方块的问题

from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QFont

from config.settings import Settings
from utils.logger import setup_logging
from utils.constants import APP_NAME
from views.main_window import MainWindow
from controllers.app_controller import AppController


def apply_global_stylesheet(app: QApplication) -> None:
    """应用全局样式表"""
    stylesheet = """
    QMainWindow {
        background-color: #f5f6fa;
    }
    QWidget {
        font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
        font-size: 13px;
    }
    QPushButton {
        background-color: #4a90d9;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 6px 16px;
        min-height: 28px;
    }
    QPushButton:hover {
        background-color: #357abd;
    }
    QPushButton:pressed {
        background-color: #2a5f9e;
    }
    QPushButton:disabled {
        background-color: #b0c4de;
    }
    QComboBox {
        border: 1px solid #c0c0c0;
        border-radius: 4px;
        padding: 4px 8px;
        min-height: 28px;
        background-color: white;
    }
    QComboBox:hover {
        border-color: #4a90d9;
    }
    QComboBox::drop-down {
        border: none;
    }
    QTableWidget {
        border: 1px solid #dcdcdc;
        gridline-color: #e8e8e8;
        background-color: white;
        alternate-background-color: #f8f9fc;
        selection-background-color: #cce0ff;
    }
    QTableWidget::item {
        padding: 4px 8px;
    }
    QHeaderView::section {
        background-color: #e8edf2;
        border: 1px solid #d0d0d0;
        padding: 4px 8px;
        font-weight: bold;
    }
    QListWidget {
        border: 1px solid #dcdcdc;
        background-color: white;
    }
    QListWidget::item {
        padding: 4px 8px;
    }
    QListWidget::item:selected {
        background-color: #cce0ff;
        color: black;
    }
    QSplitter::handle {
        background-color: #d0d0d0;
        width: 2px;
    }
    QProgressBar {
        border: 1px solid #d0d0d0;
        border-radius: 4px;
        text-align: center;
        background-color: #e8e8e8;
    }
    QProgressBar::chunk {
        background-color: #4a90d9;
        border-radius: 3px;
    }
    QFrame#stat_card {
        background-color: white;
        border: 1px solid #e0e0e0;
        border-radius: 6px;
        padding: 12px;
    }
    QLabel#stat_title {
        font-size: 12px;
        color: #888;
    }
    QLabel#stat_value {
        font-size: 20px;
        font-weight: bold;
        color: #333;
    }
    QMessageBox {
        background-color: #f5f6fa;
    }
    QGroupBox {
        font-weight: bold;
        border: 1px solid #d0d0d0;
        border-radius: 6px;
        margin-top: 8px;
        padding-top: 16px;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 4px;
    }
    """
    app.setStyleSheet(stylesheet)


def main():
    """应用程序主入口"""
    # 初始化日志（日志目录设为项目根目录下的 logs/，用绝对路径避免从其他目录运行时权限问题）
    setup_logging(log_dir=os.path.join(_PROJECT_ROOT, "logs"))

    # 加载配置
    settings = Settings()
    settings.load()

    # 创建 Qt 应用
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(settings.get("app.version", "1.0.0"))

    # 设置默认字体
    font = QFont("Microsoft YaHei", 10)
    font.setFamilies(["Microsoft YaHei", "Segoe UI", "sans-serif"])
    app.setFont(font)

    # 高 DPI 支持（PyQt6 原生支持，无需手动设置）

    # 应用全局样式
    apply_global_stylesheet(app)

    # 创建主窗口
    main_window = MainWindow()

    # 创建主控制器
    controller = AppController(main_window, settings)

    # 显示窗口
    main_window.show()

    # 运行事件循环
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
