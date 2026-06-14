"""聚类分析功能控制器"""

import logging

import numpy as np
from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QMessageBox

from views.main_window import MainWindow

logger = logging.getLogger(__name__)

# 聚类器注册表
_CLUSTERER_REGISTRY = None  # 由 AppController 注入


class ClusterController(QObject):
    """负责聚类分析全流程：特征提取 → 创建聚类器 → 异步执行 → 结果处理"""

    def __init__(self, main_window: MainWindow, models: dict, parent: QObject) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._settings = models["settings"]
        self._analysis_model = models["analysis"]
        self._project_model = models["project"]
        self._feature_extractor = models["feature_extractor"]
        self._analysis_controller = models["analysis_controller"]
        self._import_ctrl = models["import_controller"]

        toolbar = main_window.toolbar_view
        toolbar.cluster_requested.connect(self.run_clustering)

        self._current_results: dict = {}
        self._current_contribution: list[dict] = []

    @property
    def current_results(self) -> dict:
        return self._current_results

    @property
    def current_contribution(self) -> list[dict]:
        return self._current_contribution

    def run_clustering(self, algorithm: str) -> None:
        if not self._analysis_model.signals:
            QMessageBox.information(self._mw, "提示", "请先导入信号文件")
            return

        # ★ 清除时域图上的旧异常标注，避免跨分析类型残留
        self._mw.preview_view.clear_anomaly_regions()

        signal_data = self._import_ctrl.get_active_signal()
        if signal_data is None:
            return

        channel_idx = self._import_ctrl.get_active_channel()
        data = signal_data.get_channel(channel_idx)

        self._mw.status_bar.show_message("正在提取特征...")
        features = self._feature_extractor.extract_all(data, signal_data.fs)

        algo_params = self._settings.get_algorithm_params(algorithm)
        cls = _CLUSTERER_REGISTRY.get(algorithm) if _CLUSTERER_REGISTRY else None
        if cls is None:
            raise ValueError(f"未知聚类算法: {algorithm}")
        clusterer = cls(**algo_params)

        self._mw.status_bar.show_message(f"正在执行 {algorithm} 聚类...")
        self._mw.status_bar.set_progress(0)

        self._analysis_controller.run_clustering_async(clusterer, features, {
            "algorithm": algorithm,
            "signal_data": signal_data,
            "channel_idx": channel_idx,
            "features": features,
        })

    def handle_result(self, result: dict) -> None:
        try:
            labels = np.asarray(result.get("labels", np.array([])))
            algorithm = result.get("algorithm", "unknown")
            signal_data = result.get("signal_data")
            features = result.get("features")
            probabilities = result.get("probabilities")
            bic = result.get("bic")
            aic = result.get("aic")

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = int(np.sum(labels == -1)) if -1 in labels else 0
            result_payload = {
                "labels": labels,
                "algorithm": algorithm,
                "n_clusters": n_clusters,
            }
            state_algorithm = algorithm

            if probabilities is not None:
                probabilities = np.asarray(probabilities, dtype=float)
                if probabilities.ndim == 2 and probabilities.shape[0] == labels.shape[0]:
                    result_payload["probabilities"] = probabilities
                    result_payload["mean_confidence"] = float(np.mean(np.max(probabilities, axis=1)))
                    state_algorithm = (
                        f"{state_algorithm} | mean confidence="
                        f"{result_payload['mean_confidence']:.3f}"
                    )

            if bic is not None:
                result_payload["bic"] = float(bic)
                state_algorithm = f"{state_algorithm} | BIC={float(bic):.1f}"

            if aic is not None:
                result_payload["aic"] = float(aic)

            if signal_data is not None:
                signal_id = signal_data.metadata.get("source", "signal_1")
                self._analysis_model.set_clustering_result(signal_id, result_payload)
                self._current_results[signal_id] = result_payload

            if features is not None:
                self._mw.cluster_view.plot(features, labels)
                contribution = self._feature_extractor.compute_contribution(
                    features,
                    labels,
                    method="all",
                    feature_keys=self._feature_extractor.enabled_features,
                )
                self._current_contribution = contribution
                self._mw.analysis_view.update_feature_contribution(contribution)

            self._mw.status_bar.show_message(
                f"聚类完成: {n_clusters} 个簇, {n_noise} 个噪声点", 5000
            )
            self._mw.status_bar.set_progress(None)
            self._mw.analysis_view.update_clustering_state(
                done=True, n_clusters=n_clusters, algorithm=state_algorithm
            )
            self._mw.nav_bar.set_current_index(4)

            self._project_model.add_history("聚类分析", {
                "algorithm": algorithm, "n_clusters": n_clusters, "n_noise": n_noise,
                "bic": result_payload.get("bic"), "aic": result_payload.get("aic"),
            })
            logger.info(f"聚类完成: {algorithm}, 簇数: {n_clusters}")

        except Exception as e:
            logger.error(f"处理聚类结果失败: {e}")
            self._mw.status_bar.show_message(f"处理聚类结果失败: {e}")
            self._mw.status_bar.set_progress(None)
