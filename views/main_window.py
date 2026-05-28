"""主窗口视图"""

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QStackedWidget, QVBoxLayout,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon

from views.navigation_bar import NavigationBar
from views.status_bar import StatusBarWidget
from views.import_view import ImportView
from views.preview_view import PreviewView
from views.analysis_view import AnalysisView
from views.result_view import ResultView
from views.cluster_view import ClusterView
from views.toolbar_view import ToolbarView
from utils.constants import APP_NAME, NAV_ITEMS


class MainWindow(QMainWindow):
    """应用程序主窗口

    左侧导航栏 + 右侧工作区（QStackedWidget）+ 底部状态栏
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_NAME)
        self.resize(1280, 800)
        self.setMinimumSize(960, 600)

        self._setup_ui()
        self._setup_connections()

    def _setup_ui(self) -> None:
        """构建 UI 布局"""
        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 水平布局：导航 + 工作区
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 左侧导航栏
        self._nav_bar = NavigationBar()
        self._nav_bar.setFixedWidth(60)

        # 右侧垂直布局：工具栏 + 堆叠视图
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 4, 4, 0)
        right_layout.setSpacing(4)

        # 工具栏
        self._toolbar = ToolbarView()
        right_layout.addWidget(self._toolbar)

        # 堆叠工作区
        self._stacked = QStackedWidget()

        # 页面 0：导入视图
        self._import_view = ImportView()
        self._stacked.addWidget(self._import_view)

        # 页面 1：预览视图
        self._preview_view = PreviewView()
        self._stacked.addWidget(self._preview_view)

        # 页面 2：分析概览视图
        self._analysis_view = AnalysisView()
        self._stacked.addWidget(self._analysis_view)

        # 页面 3：结果视图
        self._result_view = ResultView()
        self._stacked.addWidget(self._result_view)

        # 页面 4：聚类视图
        self._cluster_view = ClusterView()
        self._stacked.addWidget(self._cluster_view)

        right_layout.addWidget(self._stacked, stretch=1)

        main_layout.addWidget(self._nav_bar)
        main_layout.addWidget(right_widget, stretch=1)

        # 右侧参数面板（默认隐藏）
        self._param_panel = None
        self._main_layout = main_layout

        # 底部状态栏
        self._status_bar_widget = StatusBarWidget()
        self.setStatusBar(self._status_bar_widget)

    def _setup_connections(self) -> None:
        """连接信号与槽"""
        # 导航栏页面切换 → 堆叠视图切换
        self._nav_bar.page_changed.connect(self._on_page_changed)

    def _on_page_changed(self, page_index: int) -> None:
        """处理导航切换"""
        if 0 <= page_index < self._stacked.count():
            self._stacked.setCurrentIndex(page_index)

    @property
    def nav_bar(self) -> NavigationBar:
        """获取导航栏"""
        return self._nav_bar

    @property
    def stacked_widget(self) -> QStackedWidget:
        """获取堆叠工作区"""
        return self._stacked

    @property
    def import_view(self) -> ImportView:
        """获取导入视图"""
        return self._import_view

    @property
    def preview_view(self) -> PreviewView:
        """获取预览视图"""
        return self._preview_view

    @property
    def result_view(self) -> ResultView:
        """获取结果视图"""
        return self._result_view

    @property
    def cluster_view(self) -> ClusterView:
        """获取聚类视图"""
        return self._cluster_view

    @property
    def analysis_view(self) -> "AnalysisView":
        """获取分析概览视图"""
        return self._analysis_view

    @property
    def toolbar_view(self) -> ToolbarView:
        """获取工具栏视图"""
        return self._toolbar

    @property
    def status_bar(self) -> StatusBarWidget:
        """获取状态栏"""
        return self._status_bar_widget

    # ---- 参数面板 ----

    def set_param_panel(self, panel) -> None:
        """挂载参数面板（由 AppController 调用）

        Args:
            panel: ParamPanel 实例
        """
        self._param_panel = panel
        panel.setFixedWidth(240)
        panel.setVisible(False)
        self._main_layout.addWidget(panel)

    def toggle_param_panel(self) -> None:
        """切换参数面板显隐"""
        if self._param_panel is not None:
            visible = not self._param_panel.isVisible()
            self._param_panel.setVisible(visible)
