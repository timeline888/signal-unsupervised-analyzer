"""应用程序主控制器"""

import copy
import logging
from typing import Optional

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QMessageBox, QFileDialog

from config.settings import Settings
from core.signal_data import SignalData
from core.signal_io import SignalIO
from core.preprocessing import Preprocessor
import algorithms

# 算法注册表（通过 algorithms/__init__.py 导出，无需逐个 import）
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
from algorithms.feature_extractor import FeatureExtractor
from models.analysis_model import AnalysisModel
from models.channel_model import ChannelModel
from models.project_model import ProjectModel
from controllers.analysis_controller import AnalysisController
from controllers.export_controller import ExportController
from report.html_report import HtmlReportGenerator, ReportContext
from views.main_window import MainWindow
from views.param_panel import ParamPanel
from utils.constants import FILE_FILTERS

logger = logging.getLogger(__name__)


class AppController(QObject):
    """应用程序主控制器

    持有所有 Model/View/算法实例引用，连接所有 PyQt 信号/槽。
    协调整体工作流：导入 → 预处理 → 检测 → 聚类 → 报告 → 导出。
    """

    # 算法注册表：key → 构造器
    _DETECTOR_REGISTRY: dict = {
        "isolation_forest": IsolationForestDetector,
        "one_class_svm": OneClassSVMDetector,
        "autoencoder": AutoEncoderDetector,
        "lof": LOFDetector,
        "elliptic_envelope": EllipticEnvelopeDetector,
    }

    _CLUSTERER_REGISTRY: dict = {
        "kmeans": KMeansClusterer,
        "dbscan": DBSCANClusterer,
        "gmm": GMMClusterer,
    }

    def __init__(self, main_window: MainWindow, settings: Settings) -> None:
        super().__init__()
        self._main_window = main_window
        self._settings = settings

        # 模型
        self._analysis_model = AnalysisModel(self)
        self._channel_model = ChannelModel(self)
        self._project_model = ProjectModel(self)

        # 信号 I/O
        self._signal_io = SignalIO()

        # 特征提取器
        enabled_features = settings.get("preprocessing.enabled_features", [])
        self._feature_extractor = FeatureExtractor(
            window_size=settings.get("preprocessing.window_size", 1024),
            overlap_ratio=settings.get("preprocessing.overlap_ratio", 0.5),
            enabled_features=enabled_features if enabled_features else None,
        )

        # 异步分析控制器
        self._analysis_controller = AnalysisController(self)

        # 导出控制器
        self._export_controller = ExportController()

        # 报告生成器
        self._report_generator = HtmlReportGenerator()

        # 参数面板（创建后挂载到主窗口右侧）
        self._param_panel = ParamPanel()
        self._main_window.set_param_panel(self._param_panel)

        # 当前检测/聚类结果缓存
        self._current_detection_results: dict = {}
        self._current_clustering_results: dict = {}
        self._processed_signal = None   # 预处理后的信号缓存（不覆盖原始数据）

        # 连接信号
        self._connect_signals()

        # 同步初始特征选择到 UI
        init_features = self._feature_extractor.enabled_features
        if init_features:
            self._main_window.preview_view.set_enabled_features(init_features)

        # 初始状态
        self._main_window.toolbar_view.set_buttons_enabled(False)
        self._main_window.status_bar.show_message("就绪 - 请导入信号文件")

        logger.info("AppController 初始化完成")

    def _connect_signals(self) -> None:
        """连接所有信号与槽"""
        # 导入
        import_view = self._main_window.import_view
        import_view.files_added.connect(self.import_files)
        import_view.channel_changed.connect(self._on_channel_selection_changed)

        # 工具栏
        toolbar = self._main_window.toolbar_view
        toolbar.detect_requested.connect(self.run_detection)
        toolbar.cluster_requested.connect(self.run_clustering)
        toolbar.report_requested.connect(self.generate_report)
        toolbar.export_requested.connect(self.export_results)
        toolbar.preprocess_requested.connect(self.run_preprocessing)
        toolbar.param_toggle_requested.connect(self._toggle_param_panel)
        toolbar.algo_selection_changed.connect(self._on_algo_selection_changed)

        # 参数面板
        self._param_panel.apply_requested.connect(self._on_param_panel_apply)

        # 分析控制器
        self._analysis_controller.detection_finished.connect(self._on_detection_finished)
        self._analysis_controller.clustering_finished.connect(self._on_clustering_finished)
        self._analysis_controller.error_occurred.connect(self._on_analysis_error)
        self._analysis_controller.progress_updated.connect(
            lambda v: self._main_window.status_bar.set_progress(v)
        )

        # Model → View 自动同步（数据变更驱动 UI 刷新）
        self._analysis_model.changed.connect(self._on_analysis_model_changed)
        self._channel_model.mode_changed.connect(self._on_channel_mode_changed)

        # 分析概览视图：页面跳转
        self._main_window.analysis_view.goto_page.connect(
            lambda idx: self._main_window.nav_bar.set_current_index(idx)
        )

        # 预览视图：预处理参数变更
        self._main_window.preview_view.preprocessing_params_changed.connect(
            self._on_preprocessing_params_changed
        )

        # 预览视图：特征选择变更
        self._main_window.preview_view.features_selection_changed.connect(
            self._on_features_selection_changed
        )

    # ---- 导入 ----

    def import_files(self, filepaths: list[str]) -> None:
        """导入信号文件

        Args:
            filepaths: 文件路径列表
        """
        for filepath in filepaths:
            try:
                signal_data = SignalData.load_from_file(filepath)
                signal_id = self._analysis_model.add_signal(signal_data)

                # 更新通道模型
                if self._channel_model.n_channels == 0:
                    self._channel_model.update_from_signal(
                        signal_data.n_channels, signal_data.channel_names
                    )
                    self._main_window.import_view.update_channel_list(
                        signal_data.channel_names
                    )
                    # 启用通道选择框（数据已加载完成）
                    self._main_window.import_view.set_channel_combo_enabled(True)

                self._project_model.add_history(
                    "导入文件", {"file": filepath, "signal_id": signal_id}
                )

                self._main_window.status_bar.show_message(
                    f"导入成功: {filepath} ({signal_data.n_channels} 通道, {signal_data.n_samples} 点)", 5000
                )

            except Exception as e:
                logger.error(f"导入文件失败: {filepath} - {e}")
                QMessageBox.warning(
                    self._main_window, "导入失败",
                    f"无法导入文件:\n{filepath}\n\n错误: {str(e)}"
                )

        # 如果有信号数据，启用操作按钮并切换到预览
        if self._analysis_model.signals:
            self._processed_signal = None  # 新数据导入后清除旧的预处理结果
            self._main_window.toolbar_view.set_buttons_enabled(True)
            # 自动预览第一个信号
            first_signal = self._analysis_model.signals[0]
            self._main_window.preview_view.set_signal(first_signal, 0)
            # 更新预览页面信息栏
            self._main_window.preview_view.update_info(
                filename=first_signal.metadata.get("source", "signal_1"),
                n_channels=first_signal.n_channels,
                fs=first_signal.fs,
                duration=first_signal.duration,
                window_size=self._feature_extractor._window_size,
                overlap_ratio=self._feature_extractor._overlap_ratio,
            )
            # 更新分析概览视图
            self._main_window.analysis_view.update_data_info(
                filename=first_signal.metadata.get("source", "signal_1"),
                n_channels=first_signal.n_channels,
                fs=first_signal.fs,
                duration=first_signal.duration,
                window_size=self._feature_extractor._window_size,
                overlap_ratio=self._feature_extractor._overlap_ratio,
            )
            self._main_window.nav_bar.set_current_index(1)  # 切换到预览页

    def _on_channel_selection_changed(self, channel_idx: int) -> None:
        """通道选择变更时更新预览"""
        if not self._analysis_model.signals:
            return
        signal_data = self._processed_signal if self._processed_signal is not None else self._analysis_model.signals[0]
        self._main_window.preview_view.set_signal(signal_data, channel_idx)

    # ---- 预处理 ----

    def run_preprocessing(self) -> None:
        """执行预处理流水线

        保留原始信号，将处理后的信号作为 _processed_signal 缓存。
        用户可重新执行预处理（不同参数）而不丢失原始数据。
        """
        if not self._analysis_model.signals:
            QMessageBox.information(self._main_window, "提示", "请先导入信号文件")
            return

        preproc_params = self._settings.get_preprocessing_params()
        steps = [
            {"method": "detrend", "params": {"method": preproc_params.get("detrend_method", "linear")}},
            {"method": f"normalize_{preproc_params.get('normalize_method', 'minmax')}"},
        ]

        try:
            result = Preprocessor.pipeline(
                self._analysis_model.signals[0].data, steps
            )
            # 创建预处理后的 SignalData（不替换原始数据）
            self._processed_signal = SignalData(
                data=result,
                fs=self._analysis_model.signals[0].fs,
                channel_names=self._analysis_model.signals[0].channel_names,
                metadata={"preprocessed": True, "source": self._analysis_model.signals[0].metadata.get("source", "signal_1")},
            )

            self._main_window.preview_view.set_signal(self._processed_signal, 0)
            self._main_window.status_bar.show_message("预处理完成（原始数据已保留）", 3000)
            logger.info("预处理完成，原始数据已保留")

        except Exception as e:
            logger.error(f"预处理失败: {e}")
            QMessageBox.warning(self._main_window, "预处理失败", str(e))

    def _on_preprocessing_params_changed(self, window_size: int, overlap_ratio: float) -> None:
        """预处理参数变更处理"""
        self._feature_extractor._window_size = window_size
        self._feature_extractor._overlap_ratio = overlap_ratio
        self._main_window.status_bar.show_message(
            f"预处理参数已更新: 窗口={window_size}, 重叠={overlap_ratio:.0%}", 3000
        )
        logger.info(f"预处理参数更新: window_size={window_size}, overlap_ratio={overlap_ratio}")

    def _on_features_selection_changed(self, feature_keys: list[str]) -> None:
        """特征选择变更处理"""
        self._feature_extractor.set_enabled_features(feature_keys)
        n = len(feature_keys) if feature_keys else 19
        self._main_window.status_bar.show_message(
            f"特征选择已更新: {n} 个特征启用", 3000
        )
        # 持久化到配置文件
        self._settings.set("preprocessing.enabled_features", feature_keys)
        logger.info(f"特征选择更新: {n} 个特征 -> {feature_keys}")

    def _on_analysis_model_changed(self) -> None:
        """AnalysisModel 数据变更 → 自动刷新 AnalysisView 和工具栏状态"""
        has_data = bool(self._analysis_model.signals)
        self._main_window.toolbar_view.set_buttons_enabled(has_data)
        if has_data:
            sig = self._analysis_model.signals[0]
            self._main_window.analysis_view.update_data_info(
                filename=sig.metadata.get("source", "signal_1"),
                n_channels=sig.n_channels,
                fs=sig.fs,
                duration=sig.duration,
                window_size=self._feature_extractor._window_size,
                overlap_ratio=self._feature_extractor._overlap_ratio,
            )

    def _on_channel_mode_changed(self, mode: str) -> None:
        """通道模式变更 → 通知相关视图"""
        logger.debug(f"通道模式变更: {mode}")

    # ---- 异常检测 ----

    def run_detection(self, algorithm: str) -> None:
        """执行异常检测

        Args:
            algorithm: 算法名称 ('isolation_forest', 'one_class_svm', 'autoencoder')
        """
        if not self._analysis_model.signals:
            QMessageBox.information(self._main_window, "提示", "请先导入信号文件")
            return

        # 优先使用预处理后的信号
        signal_data = self._processed_signal if self._processed_signal is not None else self._analysis_model.signals[0]
        channel_idx = self._main_window.import_view.get_selected_channel()

        # 获取算法参数（参数面板值优先于 YAML 默认值）
        # 深拷贝防止污染 Settings 内部数据
        algo_params = copy.deepcopy(self._settings.get_algorithm_params(algorithm))
        panel_params = self._param_panel.get_current_params()

        # 过滤面板参数：只保留当前算法支持的参数，防止切换算法后残留旧参数
        from views.param_panel import ParamPanel
        valid_keys = set(
            ParamPanel._ALGORITHM_PARAMS.get("detector", {}).get(algorithm, {}).keys()
        )
        filtered_panel_params = {k: v for k, v in panel_params.items() if k in valid_keys}
        algo_params.update(filtered_panel_params)

        # 创建检测器
        detector = self._create_detector(algorithm, algo_params)

        # 提取通道数据
        data = signal_data.get_channel(channel_idx)

        # 使用 FeatureExtractor 统一的滑动窗口切分
        window_data = self._feature_extractor.slide_window(data) if data.ndim == 1 else data

        self._main_window.status_bar.show_message(f"正在执行 {algorithm} 异常检测...")
        self._main_window.status_bar.set_progress(0)

        # 异步执行
        self._analysis_controller.run_detection_async(detector, window_data, {
            "algorithm": algorithm,
            "signal_data": signal_data,
            "channel_idx": channel_idx,
            "window_size": window_size,
            "step": step,
        })

    def _create_detector(self, algorithm: str, params: dict):
        """从注册表创建检测器实例"""
        cls = _DETECTOR_REGISTRY.get(algorithm)
        if cls is None:
            raise ValueError(f"未知检测算法: {algorithm}")
        return cls(**params)

    def _on_detection_finished(self, result: dict) -> None:
        """检测完成的回调"""
        try:
            labels = result.get("labels", np.array([]))
            scores = result.get("scores", np.array([]))
            algorithm = result.get("algorithm", "unknown")
            signal_data = result.get("signal_data")
            channel_idx = result.get("channel_idx", 0)
            window_size = result.get("window_size", 1024)
            step = result.get("step", 512)

            if signal_data is None:
                return

            # 将窗口级标签映射回采样点（使用投票策略减少虚警）
            n_samples = signal_data.n_samples
            point_labels = np.zeros(n_samples, dtype=int)
            point_scores = np.zeros(n_samples, dtype=float)
            point_counts = np.zeros(n_samples, dtype=int)  # 每个采样点的窗口覆盖数

            for i, (lbl, scr) in enumerate(zip(labels, scores)):
                w_start = i * step
                w_end = min(w_start + window_size, n_samples)
                # 累加标签和分数（用于后续投票）
                point_labels[w_start:w_end] += lbl
                point_scores[w_start:w_end] += scr
                point_counts[w_start:w_end] += 1

            # 多数投票：覆盖数 > 1 时，至少一半窗口标记为异常才判定异常
            point_counts_safe = np.maximum(point_counts, 1)
            point_labels = (point_labels >= (point_counts_safe + 1) // 2).astype(int)
            point_scores = point_scores / point_counts_safe

            # 保存结果到模型
            signal_id = signal_data.metadata.get("source", "signal_1")
            detection_result = {
                "labels": point_labels,
                "scores": point_scores,
                "algorithm": algorithm,
                "params": result.get("params", {}),
            }
            self._analysis_model.set_detection_result(signal_id, channel_idx, detection_result)
            # 同步更新报告用的缓存
            self._current_detection_results[signal_id] = {channel_idx: detection_result}

            # 更新结果视图
            self._main_window.result_view.update_results({
                "labels": point_labels,
                "scores": point_scores,
                "algorithm": algorithm,
                "time_axis": signal_data.time_axis,
                "channel_names": signal_data.channel_names,
                "channel_idx": channel_idx,
            })

            # 标注异常区间
            anomaly_indices = np.where(point_labels == 1)[0]
            if len(anomaly_indices) > 0:
                # 合并连续异常点
                intervals = self._merge_intervals(anomaly_indices, signal_data.fs)
                self._main_window.preview_view.add_anomaly_regions(intervals)

            self._main_window.status_bar.show_message(
                f"检测完成: 发现 {len(anomaly_indices)} 个异常点 / {n_samples} 总点",
                5000,
            )
            self._main_window.status_bar.set_progress(None)
            # 更新分析概览视图
            self._main_window.analysis_view.update_detection_state(
                done=True, n_anomalies=int(len(anomaly_indices)), algorithm=algorithm,
            )
            self._main_window.nav_bar.set_current_index(3)  # 切换到结果页

            self._project_model.add_history("异常检测", {
                "algorithm": algorithm,
                "n_anomalies": int(len(anomaly_indices)),
            })

            logger.info(f"异常检测完成: {algorithm}, 异常点: {len(anomaly_indices)}")

        except Exception as e:
            logger.error(f"处理检测结果失败: {e}")
            self._main_window.status_bar.show_message(f"处理结果失败: {e}")
            self._main_window.status_bar.set_progress(None)

    def _merge_intervals(self, indices: np.ndarray, fs: float) -> list[tuple[float, float]]:
        """合并连续的异常索引为时间区间

        Args:
            indices: 异常点索引数组
            fs: 采样率

        Returns:
            [(start_sec, end_sec), ...]
        """
        if len(indices) == 0:
            return []

        intervals: list[tuple[float, float]] = []
        start_idx = indices[0]
        prev_idx = indices[0]

        for idx in indices[1:]:
            if idx > prev_idx + 1:
                intervals.append((start_idx / fs, (prev_idx + 1) / fs))
                start_idx = idx
            prev_idx = idx

        intervals.append((start_idx / fs, (prev_idx + 1) / fs))
        return intervals

    # ---- 聚类 ----

    def run_clustering(self, algorithm: str) -> None:
        """执行聚类分析

        Args:
            algorithm: 算法名称 ('kmeans', 'dbscan')
        """
        if not self._analysis_model.signals:
            QMessageBox.information(self._main_window, "提示", "请先导入信号文件")
            return

        # 优先使用预处理后的信号
        signal_data = self._processed_signal if self._processed_signal is not None else self._analysis_model.signals[0]
        channel_idx = self._main_window.import_view.get_selected_channel()
        data = signal_data.get_channel(channel_idx)

        # 提取特征
        self._main_window.status_bar.show_message("正在提取特征...")
        features = self._feature_extractor.extract_all(data, signal_data.fs)

        # 创建聚类器
        algo_params = self._settings.get_algorithm_params(algorithm)
        clusterer = self._create_clusterer(algorithm, algo_params)

        self._main_window.status_bar.show_message(f"正在执行 {algorithm} 聚类...")
        self._main_window.status_bar.set_progress(0)

        self._analysis_controller.run_clustering_async(clusterer, features, {
            "algorithm": algorithm,
            "signal_data": signal_data,
            "channel_idx": channel_idx,
            "features": features,
        })

    def _create_clusterer(self, algorithm: str, params: dict):
        """从注册表创建聚类器实例"""
        cls = _CLUSTERER_REGISTRY.get(algorithm)
        if cls is None:
            raise ValueError(f"未知聚类算法: {algorithm}")
        return cls(**params)

    def _on_clustering_finished(self, result: dict) -> None:
        """聚类完成的回调"""
        try:
            labels = result.get("labels", np.array([]))
            algorithm = result.get("algorithm", "unknown")
            signal_data = result.get("signal_data")
            features = result.get("features")

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = int(np.sum(labels == -1)) if -1 in labels else 0

            # 保存到模型
            if signal_data is not None:
                signal_id = signal_data.metadata.get("source", "signal_1")
                self._analysis_model.set_clustering_result(signal_id, {
                    "labels": labels,
                    "algorithm": algorithm,
                    "n_clusters": n_clusters,
                })
                self._current_clustering_results[signal_id] = {
                    "labels": labels,
                    "algorithm": algorithm,
                    "n_clusters": n_clusters,
                }

            # 更新聚类视图
            if features is not None:
                self._main_window.cluster_view.plot(features, labels)

                # 计算特征贡献度排名
                contribution = self._feature_extractor.compute_contribution(
                    features, labels, method="all"
                )
                self._main_window.analysis_view.update_feature_contribution(
                    contribution
                )

            self._main_window.status_bar.show_message(
                f"聚类完成: {n_clusters} 个簇, {n_noise} 个噪声点", 5000
            )
            self._main_window.status_bar.set_progress(None)
            # 更新分析概览视图
            self._main_window.analysis_view.update_clustering_state(
                done=True, n_clusters=n_clusters, algorithm=algorithm,
            )
            self._main_window.nav_bar.set_current_index(4)  # 切换到聚类页

            self._project_model.add_history("聚类分析", {
                "algorithm": algorithm,
                "n_clusters": n_clusters,
                "n_noise": n_noise,
            })

            logger.info(f"聚类完成: {algorithm}, 簇数: {n_clusters}")

        except Exception as e:
            logger.error(f"处理聚类结果失败: {e}")
            self._main_window.status_bar.show_message(f"处理聚类结果失败: {e}")
            self._main_window.status_bar.set_progress(None)

    # ---- 报告生成 ----

    def generate_report(self) -> None:
        """生成 HTML 分析报告"""
        if not self._analysis_model.signals:
            QMessageBox.information(self._main_window, "提示", "请先执行分析")
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self._main_window, "保存报告", "analysis_report.html", "HTML 文件 (*.html)"
        )
        if not filepath:
            return

        try:
            # 优先使用预处理后的信号
            signal_data = self._processed_signal if self._processed_signal is not None else self._analysis_model.signals[0]

            # 获取时域图和频谱图的 Figure
            preview = self._main_window.preview_view
            time_fig = preview.time_plot.figure
            spectrum_fig = preview.spectrum_plot.figure

            # 获取聚类图
            cluster_fig = self._main_window.cluster_view.figure

            # 获取检测参数摘要
            params_summary = {
                "preprocessing": self._settings.get_preprocessing_params(),
                "detection": self._settings.get_algorithm_params(
                    self._main_window.toolbar_view.get_selected_detector()
                ),
            }

            # 生成报告
            context = ReportContext(
                filepath=filepath,
                signal_data=signal_data,
                results=self._current_detection_results,
                time_figure=time_fig,
                spectrum_figure=spectrum_fig,
                cluster_figure=cluster_fig,
                params_summary=params_summary,
            )
            self._report_generator.generate(context)

            self._main_window.status_bar.show_message(f"报告已保存: {filepath}", 5000)
            self._project_model.add_history("生成报告", {"filepath": filepath})
            logger.info(f"报告生成: {filepath}")

        except Exception as e:
            logger.error(f"报告生成失败: {e}")
            QMessageBox.warning(self._main_window, "报告生成失败", str(e))

    # ---- 导出 ----

    def export_results(self) -> None:
        """导出分析结果"""
        if not self._analysis_model.signals:
            QMessageBox.information(self._main_window, "提示", "请先执行分析")
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self._main_window, "导出检测结果", "detection_results.csv", "CSV 文件 (*.csv)"
        )
        if not filepath:
            return

        try:
            self._export_controller.export_detection_csv(
                self._analysis_model, filepath
            )
            self._main_window.status_bar.show_message(f"结果已导出: {filepath}", 5000)
            logger.info(f"结果导出: {filepath}")

        except Exception as e:
            logger.error(f"导出失败: {e}")
            QMessageBox.warning(self._main_window, "导出失败", str(e))

    def set_channel_mode(self, mode: str) -> None:
        """设置通道分析模式

        Args:
            mode: 'independent' 或 'merged'
        """
        self._channel_model.set_mode(mode)
        self._analysis_model.analysis_mode = mode

    def _on_analysis_error(self, error_msg: str) -> None:
        """后台分析错误的回调"""
        logger.error(f"分析错误: {error_msg}")
        self._main_window.status_bar.show_message(f"分析失败: {error_msg}")
        self._main_window.status_bar.set_progress(None)
        QMessageBox.warning(self._main_window, "分析错误", f"分析过程出错:\n{error_msg}")

    # ---- 参数面板 ----

    def _toggle_param_panel(self) -> None:
        """切换参数面板显隐"""
        self._main_window.toggle_param_panel()

    def _on_algo_selection_changed(self, algo_type: str) -> None:
        """算法选择变更时更新参数面板"""
        toolbar = self._main_window.toolbar_view
        detector = toolbar.get_selected_detector()
        clusterer = toolbar.get_selected_clusterer()

        # 优先显示当前活跃的算法参数
        # 根据上次执行的操作类型推断用户关注的算法
        if self._param_panel.isVisible():
            self._update_param_panel_for_algo(algo_type)

    def _update_param_panel_for_algo(self, algo_type: str) -> None:
        """根据当前工具栏选择更新参数面板"""
        toolbar = self._main_window.toolbar_view
        
        if algo_type == "clusterer":
            clusterer = toolbar.get_selected_clusterer()
            self._param_panel.build_for_algorithm("clusterer", clusterer)
            defaults = self._settings.get_algorithm_params(clusterer)
        else:  # detector
            detector = toolbar.get_selected_detector()
            self._param_panel.build_for_algorithm("detector", detector)
            defaults = self._settings.get_algorithm_params(detector)
        
        if defaults:
            self._param_panel.set_params(defaults)

    def _on_param_panel_apply(self, params: dict) -> None:
        """用户点击"应用参数"按钮"""
        self._main_window.status_bar.show_message("参数已更新", 2000)
        logger.info(f"参数面板应用: {params}")
