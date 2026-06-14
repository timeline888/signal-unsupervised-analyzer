"""工具栏视图"""

from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QPushButton, QComboBox, QLabel, QFrame,
)
from PyQt6.QtCore import pyqtSignal, Qt

from utils.constants import DETECTOR_NAMES, CLUSTERER_NAMES
from utils.i18n import _, set_language, get_language


class ToolbarView(QWidget):
    """顶部工具栏视图

    算法选择下拉框 + 操作按钮行。

    信号:
        detect_requested(str): 请求异常检测，参数为算法名
        cluster_requested(str): 请求聚类分析，参数为算法名
        report_requested(): 请求生成报告
        export_requested(): 请求导出结果
        preprocess_requested(): 请求预处理
    """

    detect_requested = pyqtSignal(str)
    cluster_requested = pyqtSignal(str)
    report_requested = pyqtSignal()
    export_requested = pyqtSignal()
    preprocess_requested = pyqtSignal()
    param_toggle_requested = pyqtSignal()
    algo_selection_changed = pyqtSignal(str)  # 参数: "detector" 或 "clusterer"
    language_changed = pyqtSignal(str)       # 参数: "zh_CN" | "en_US"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建 UI"""
        self.setObjectName("toolbar")
        self.setStyleSheet("""
            #toolbar {
                background-color: white;
                border-bottom: 1px solid #dcdcdc;
            }
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(8)

        # 分隔
        separator_style = """
            QFrame {
                background-color: #dcdcdc;
                border: none;
                max-height: 24px;
            }
        """

        # ---- 异常检测 ----
        self._detect_label = QLabel("异常检测:")
        layout.addWidget(self._detect_label)

        self._detector_combo = QComboBox()
        self._detector_combo.setMinimumWidth(180)
        for key, name in DETECTOR_NAMES.items():
            self._detector_combo.addItem(name, key)
        layout.addWidget(self._detector_combo)

        self._btn_detect = QPushButton("▶ 执行检测")
        self._btn_detect.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self._btn_detect)

        # 分隔
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.Shape.VLine)
        sep1.setStyleSheet(separator_style)
        layout.addWidget(sep1)

        # ---- 聚类 ----
        self._cluster_label = QLabel("聚类分析:")
        layout.addWidget(self._cluster_label)

        self._clusterer_combo = QComboBox()
        self._clusterer_combo.setMinimumWidth(150)
        for key, name in CLUSTERER_NAMES.items():
            self._clusterer_combo.addItem(name, key)
        layout.addWidget(self._clusterer_combo)

        self._btn_cluster = QPushButton("▶ 执行聚类")
        self._btn_cluster.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self._btn_cluster)

        # 分隔
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.VLine)
        sep2.setStyleSheet(separator_style)
        layout.addWidget(sep2)

        # ---- 通用操作 ----
        self._btn_params = QPushButton("⚙ 参数")
        self._btn_params.setToolTip("显示/隐藏算法参数面板")
        self._btn_params.setCheckable(True)
        self._btn_params.setStyleSheet("""
            QPushButton { background-color: #2980b9; }
            QPushButton:hover { background-color: #2471a3; }
            QPushButton:checked { background-color: #1a6daa; }
        """)
        self._btn_params.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self._btn_params)

        self._btn_preprocess = QPushButton("预处理")
        self._btn_preprocess.setStyleSheet("""
            QPushButton { background-color: #95a5a6; }
            QPushButton:hover { background-color: #7f8c8d; }
        """)
        self._btn_preprocess.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self._btn_preprocess)

        self._btn_report = QPushButton("📄 生成报告")
        self._btn_report.setStyleSheet("""
            QPushButton { background-color: #27ae60; }
            QPushButton:hover { background-color: #219a52; }
        """)
        self._btn_report.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self._btn_report)

        self._btn_export = QPushButton("💾 导出")
        self._btn_export.setStyleSheet("""
            QPushButton { background-color: #8e44ad; }
            QPushButton:hover { background-color: #7d3c98; }
        """)
        self._btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self._btn_export)

        layout.addSpacing(12)

        # 语言切换按钮
        self._lang_btn = QPushButton("🌐 EN")
        self._lang_btn.setMaximumHeight(28)
        self._lang_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._lang_btn.clicked.connect(self._on_lang_toggle)
        layout.addWidget(self._lang_btn)

        layout.addStretch()

        # 连接信号
        self._btn_detect.clicked.connect(self._on_detect)
        self._btn_cluster.clicked.connect(self._on_cluster)
        self._btn_report.clicked.connect(self.report_requested.emit)
        self._btn_export.clicked.connect(self.export_requested.emit)
        self._btn_preprocess.clicked.connect(self.preprocess_requested.emit)
        self._btn_params.clicked.connect(self.param_toggle_requested.emit)

        # 算法选择变更时同步更新参数面板
        self._detector_combo.currentIndexChanged.connect(lambda: self._on_algo_changed("detector"))
        self._clusterer_combo.currentIndexChanged.connect(lambda: self._on_algo_changed("clusterer"))

    def _on_detect(self) -> None:
        """触发异常检测"""
        algo = self._detector_combo.currentData()
        self.detect_requested.emit(algo)

    def _on_cluster(self) -> None:
        """触发聚类分析"""
        algo = self._clusterer_combo.currentData()
        self.cluster_requested.emit(algo)

    def get_selected_detector(self) -> str:
        """获取当前选中的检测器名称"""
        return self._detector_combo.currentData()

    def get_selected_clusterer(self) -> str:
        """获取当前选中的聚类器名称"""
        return self._clusterer_combo.currentData()

    def set_buttons_enabled(self, enabled: bool) -> None:
        """设置操作按钮启用状态

        Args:
            enabled: 是否启用
        """
        self._btn_detect.setEnabled(enabled)
        self._btn_cluster.setEnabled(enabled)
        self._btn_report.setEnabled(enabled)
        self._btn_export.setEnabled(enabled)
        self._btn_preprocess.setEnabled(enabled)
        self._btn_params.setEnabled(enabled)

    def _on_lang_toggle(self) -> None:
        """切换中英文"""
        current = get_language()
        new_lang = "en_US" if current == "zh_CN" else "zh_CN"
        set_language(new_lang)
        self._lang_btn.setText("🌐 中文" if new_lang == "zh_CN" else "🌐 EN")
        self.language_changed.emit(new_lang)

    def retranslate_ui(self) -> None:
        """刷新工具栏按钮文本（语言切换时调用）"""
        self._detect_label.setText(_("异常检测:"))
        self._btn_detect.setText(_("▶ 执行检测"))
        self._cluster_label.setText(_("聚类分析:"))
        self._btn_cluster.setText(_("▶ 执行聚类"))
        self._btn_preprocess.setText(_("预处理"))
        self._btn_params.setText(_("⚙ 参数"))
        self._btn_report.setText(_("📄 报告"))
        self._btn_export.setText(_("💾 导出"))
        self._lang_btn.setText(_("🌐 EN") if get_language() == "zh_CN" else "🌐 中文")

    def _on_algo_changed(self, algo_type: str) -> None:
        """算法选择变更"""
        self.algo_selection_changed.emit(algo_type)
