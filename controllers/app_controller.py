"""应用程序中介者（Mediator）

持有共享依赖（Models / FeatureExtractor / AnalysisController），
将功能域委托给专门的 Feature Controller，仅做跨域协调和路由。
"""

import logging

import numpy as np
from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QMessageBox

from config.settings import Settings
from core.signal_data import SignalData
from core.signal_io import SignalIO
from core.preprocessing import Preprocessor
import algorithms
from algorithms.feature_extractor import FeatureExtractor
from algorithms.plugin_loader import discover_plugins, merge_plugins
from models.analysis_model import AnalysisModel
from models.channel_model import ChannelModel
from models.project_model import ProjectModel
from controllers.analysis_controller import AnalysisController
from controllers.export_controller import ExportController
from controllers.import_controller import ImportController
from controllers.detect_controller import DetectController
from controllers.cluster_controller import ClusterController
from controllers.report_controller import ReportController
from report.html_report import HtmlReportGenerator
from views.main_window import MainWindow
from views.param_panel import ParamPanel

logger = logging.getLogger(__name__)

# ---- 共享注册表 ----
_DETECTOR_REGISTRY = {
    "isolation_forest": algorithms.IsolationForestDetector,
    "one_class_svm": algorithms.OneClassSVMDetector,
    "autoencoder": algorithms.AutoEncoderDetector,
    "lof": algorithms.LOFDetector,
    "elliptic_envelope": algorithms.EllipticEnvelopeDetector,
}

_CLUSTERER_REGISTRY = {
    "kmeans": algorithms.KMeansClusterer,
    "dbscan": algorithms.DBSCANClusterer,
    "gmm": algorithms.GMMClusterer,
}

# 发现外部插件
_plugins = discover_plugins()
merge_plugins(_plugins, _DETECTOR_REGISTRY, "detectors")
merge_plugins(_plugins, _CLUSTERER_REGISTRY, "clusterers")


class AppController(QObject):
    """应用程序中介者 — 创建依赖、委托功能域、跨域路由"""

    def __init__(self, main_window: MainWindow, settings: Settings) -> None:
        super().__init__()
        self._mw = main_window
        self._settings = settings

        # === 共享依赖 ===
        self._analysis_model = AnalysisModel(self)
        self._channel_model = ChannelModel(self)
        self._project_model = ProjectModel(self)
        self._signal_io = SignalIO()

        enabled_features = settings.get("preprocessing.enabled_features", [])
        self._feature_extractor = FeatureExtractor(
            window_size=settings.get("preprocessing.window_size", 1024),
            overlap_ratio=settings.get("preprocessing.overlap_ratio", 0.5),
            enabled_features=enabled_features if enabled_features else None,
        )

        self._analysis_controller = AnalysisController(self)
        self._export_controller = ExportController()
        self._report_generator = HtmlReportGenerator()
        self._param_panel = ParamPanel()
        self._mw.set_param_panel(self._param_panel)

        # === 功能域控制器（注入共享依赖） ===
        shared = {
            "settings": settings,
            "analysis": self._analysis_model,
            "channel": self._channel_model,
            "project": self._project_model,
            "feature_extractor": self._feature_extractor,
            "analysis_controller": self._analysis_controller,
            "export_controller": self._export_controller,
            "report_generator": self._report_generator,
            "param_panel": self._param_panel,
        }

        self._import_ctrl = ImportController(main_window, shared, self)
        shared["import_controller"] = self._import_ctrl

        # 注入注册表
        import controllers.detect_controller as dc_mod
        dc_mod._DETECTOR_REGISTRY = _DETECTOR_REGISTRY
        import controllers.cluster_controller as cc_mod
        cc_mod._CLUSTERER_REGISTRY = _CLUSTERER_REGISTRY

        self._detect_ctrl = DetectController(main_window, shared, self)
        self._cluster_ctrl = ClusterController(main_window, shared, self)
        shared["detect_controller"] = self._detect_ctrl
        shared["cluster_controller"] = self._cluster_ctrl

        self._report_ctrl = ReportController(main_window, shared, self)

        # === Mediator: 跨域信号路由 ===
        self._connect_mediator_signals()

        # === 初始化状态 ===
        init_features = self._feature_extractor.enabled_features
        if init_features:
            self._mw.preview_view.set_enabled_features(init_features)

        self._mw.toolbar_view.set_buttons_enabled(False)
        self._mw.status_bar.show_message("就绪 - 请导入信号文件")

        logger.info("AppController (Mediator) 初始化完成 — 4 功能域已就位")

    def _connect_mediator_signals(self) -> None:
        """Mediator 层信号：跨域路由 + 共享关注点"""
        toolbar = self._mw.toolbar_view

        # 预处理（仍由 Mediator 直接处理，逻辑简单）
        toolbar.preprocess_requested.connect(self._run_preprocessing)

        # 参数面板
        toolbar.param_toggle_requested.connect(self._mw.toggle_param_panel)
        toolbar.algo_selection_changed.connect(self._on_algo_selection_changed)
        self._param_panel.apply_requested.connect(self._on_param_panel_apply)

        # 异步分析进度 → 状态栏
        self._analysis_controller.progress_updated.connect(
            lambda v: self._mw.status_bar.set_progress(v)
        )
        self._analysis_controller.error_occurred.connect(self._on_analysis_error)

        # 检测完成 → 委托 DetectController 处理结果
        self._analysis_controller.detection_finished.connect(self._detect_ctrl.handle_result)

        # 聚类完成 → 委托 ClusterController 处理结果
        self._analysis_controller.clustering_finished.connect(self._cluster_ctrl.handle_result)

        # Model → View 自动同步
        self._analysis_model.changed.connect(self._on_analysis_model_changed)
        self._channel_model.mode_changed.connect(self._on_channel_mode_changed)

        # 分析概览页面跳转
        self._mw.analysis_view.goto_page.connect(
            lambda idx: self._mw.nav_bar.set_current_index(idx)
        )

        # 预处理参数 / 特征选择变更
        self._mw.preview_view.preprocessing_params_changed.connect(
            self._on_preprocessing_params_changed
        )
        self._mw.preview_view.features_selection_changed.connect(
            self._on_features_selection_changed
        )

        # 语言切换 → 刷新 UI 文本
        toolbar.language_changed.connect(self._on_language_changed)

    # ---- 预处理 (Mediator 直接处理) ----

    def _run_preprocessing(self) -> None:
        if not self._analysis_model.signals:
            QMessageBox.information(self._mw, "提示", "请先导入信号文件")
            return

        pp = self._settings.get_preprocessing_params()
        steps = [
            {"method": "detrend", "params": {"method": pp.get("detrend_method", "linear")}},
            {"method": f"normalize_{pp.get('normalize_method', 'minmax')}"},
        ]
        try:
            sig = self._analysis_model.signals[0]
            result = Preprocessor.pipeline(sig.data, steps)
            self._import_ctrl.processed_signal = SignalData(
                data=result, fs=sig.fs, channel_names=sig.channel_names,
                metadata={"preprocessed": True, "source": sig.metadata.get("source", "signal_1")},
            )
            self._mw.preview_view.set_signal(self._import_ctrl.processed_signal, 0)
            self._mw.status_bar.show_message("预处理完成（原始数据已保留）", 3000)
            logger.info("预处理完成")
        except Exception as e:
            logger.error(f"预处理失败: {e}")
            QMessageBox.warning(self._mw, "预处理失败", str(e))

    # ---- 参数面板路由 ----

    def _on_algo_selection_changed(self, algo_type: str) -> None:
        if not self._param_panel.isVisible():
            return
        toolbar = self._mw.toolbar_view
        if algo_type == "clusterer":
            name = toolbar.get_selected_clusterer()
            self._param_panel.build_for_algorithm("clusterer", name)
            defaults = self._settings.get_algorithm_params(name)
        else:
            name = toolbar.get_selected_detector()
            self._param_panel.build_for_algorithm("detector", name)
            defaults = self._settings.get_algorithm_params(name)
        if defaults:
            self._param_panel.set_params(defaults)

    def _on_param_panel_apply(self, params: dict) -> None:
        self._mw.status_bar.show_message("参数已更新", 2000)
        logger.info(f"参数面板应用: {params}")

    # ---- 共享关注点路由 ----

    def _on_preprocessing_params_changed(self, ws: int, ov: float) -> None:
        self._feature_extractor._window_size = ws
        self._feature_extractor._overlap_ratio = ov
        self._mw.status_bar.show_message(f"预处理参数已更新: 窗口={ws}, 重叠={ov:.0%}", 3000)

    def _on_features_selection_changed(self, keys: list[str]) -> None:
        self._feature_extractor.set_enabled_features(keys)
        n = len(keys) if keys else 19
        self._mw.status_bar.show_message(f"特征选择已更新: {n} 个特征启用", 3000)
        self._settings.set("preprocessing.enabled_features", keys)

    def _on_analysis_model_changed(self) -> None:
        has = bool(self._analysis_model.signals)
        self._mw.toolbar_view.set_buttons_enabled(has)
        if has:
            sig = self._analysis_model.signals[0]
            self._mw.analysis_view.update_data_info(
                filename=sig.metadata.get("source", "signal_1"),
                n_channels=sig.n_channels, fs=sig.fs, duration=sig.duration,
                window_size=self._feature_extractor._window_size,
                overlap_ratio=self._feature_extractor._overlap_ratio,
            )

    def _on_channel_mode_changed(self, mode: str) -> None:
        logger.debug(f"通道模式变更: {mode}")

    def _on_analysis_error(self, msg: str) -> None:
        logger.error(f"分析错误: {msg}")
        self._mw.status_bar.show_message(f"分析失败: {msg}")
        self._mw.status_bar.set_progress(None)
        QMessageBox.warning(self._mw, "分析错误", f"分析过程出错:\n{msg}")

    def _on_language_changed(self, lang: str) -> None:
        """语言切换 → 刷新导航栏 + 工具栏文本"""
        self._mw.nav_bar.retranslate_ui()
        self._mw.toolbar_view.retranslate_ui()
        self._mw.status_bar.show_message(
            "语言已切换为中文" if lang == "zh_CN" else "Language switched to English", 2000
        )
