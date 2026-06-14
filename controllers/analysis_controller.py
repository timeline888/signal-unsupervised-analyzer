"""异步分析控制器 — QThread + Worker 模式"""

import logging
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, QThread, pyqtSignal

logger = logging.getLogger(__name__)


class _AnalysisWorker(QObject):
    """后台分析工作器

    在 QThread 中执行耗时的检测/聚类计算。
    """

    finished = pyqtSignal(dict)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._task_type: str = ""
        self._algorithm = None
        self._data: np.ndarray | None = None
        self._context: dict[str, Any] = {}

    def setup(self, task_type: str, algorithm, data: np.ndarray,
              context: dict[str, Any] | None = None) -> None:
        """配置工作参数

        Args:
            task_type: 'detection' 或 'clustering'
            algorithm: 检测器/聚类器实例
            data: 输入数据
            context: 附加上下文信息
        """
        self._task_type = task_type
        self._algorithm = algorithm
        self._data = data
        self._context = context or {}

    def run(self) -> None:
        """执行后台计算"""
        try:
            if self._data is None or self._algorithm is None:
                self.error.emit("未配置工作参数")
                return

            self.progress.emit(10)

            if self._task_type == "detection":
                result = self._run_detection()
            elif self._task_type == "clustering":
                result = self._run_clustering()
            else:
                self.error.emit(f"未知任务类型: {self._task_type}")
                return

            self.progress.emit(100)
            self.finished.emit(result)

        except Exception as e:
            logger.error(f"分析工作器错误: {e}")
            self.error.emit(str(e))

    def _run_detection(self) -> dict[str, Any]:
        """执行异常检测"""
        labels = self._algorithm.fit_predict(self._data)
        self.progress.emit(80)

        return {
            "_task_type": "detection",
            "labels": labels,
            "scores": getattr(self._algorithm, "scores_", np.zeros_like(labels, dtype=float)),
            "algorithm": self._context.get("algorithm", "unknown"),
            "params": self._algorithm.get_params() if hasattr(self._algorithm, "get_params") else {},
            **self._context,
        }

    def _run_clustering(self) -> dict[str, Any]:
        """执行聚类分析"""
        labels = self._algorithm.fit_predict(self._data)
        self.progress.emit(80)

        probabilities = None
        if hasattr(self._algorithm, "predict_proba"):
            try:
                probabilities = self._algorithm.predict_proba(self._data)
            except Exception as exc:
                logger.debug("Clusterer probability output unavailable: %s", exc)

        return {
            "_task_type": "clustering",
            "labels": labels,
            "algorithm": self._context.get("algorithm", "unknown"),
            "n_clusters": getattr(self._algorithm, "n_clusters_", 0),
            "params": self._algorithm.get_params() if hasattr(self._algorithm, "get_params") else {},
            "probabilities": probabilities,
            "bic": getattr(self._algorithm, "bic", None),
            "aic": getattr(self._algorithm, "aic", None),
            **self._context,
        }


class AnalysisController(QObject):
    """异步分析控制器

    管理 QThread 生命周期，提供异步检测/聚类接口。

    信号:
        detection_finished(dict): 检测完成
        clustering_finished(dict): 聚类完成
        progress_updated(int): 进度更新 (0-100)
        error_occurred(str): 错误信息
    """

    detection_finished = pyqtSignal(dict)
    clustering_finished = pyqtSignal(dict)
    progress_updated = pyqtSignal(int)
    error_occurred = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: _AnalysisWorker | None = None

    def run_detection_async(self, detector, data: np.ndarray,
                            context: dict[str, Any] | None = None) -> None:
        """异步执行异常检测

        Args:
            detector: 检测器实例
            data: 输入数据 (n_samples, n_features)
            context: 附加上下文
        """
        self._start_worker("detection", detector, data, context)

    def run_clustering_async(self, clusterer, data: np.ndarray,
                             context: dict[str, Any] | None = None) -> None:
        """异步执行聚类分析

        Args:
            clusterer: 聚类器实例
            data: 特征数据 (n_samples, n_features)
            context: 附加上下文
        """
        self._start_worker("clustering", clusterer, data, context)

    def _start_worker(self, task_type: str, algorithm, data: np.ndarray,
                      context: dict[str, Any] | None = None) -> None:
        """启动后台工作线程

        Args:
            task_type: 'detection' 或 'clustering'
            algorithm: 算法实例
            data: 输入数据
            context: 附加上下文
        """
        # 防止快速连续点击导致的线程堆积
        if self._thread is not None and self._thread.isRunning():
            logger.warning("上一个分析任务仍在运行，请等待完成后再操作")
            self.error_occurred.emit("上一个分析任务仍在运行，请等待完成后再操作")
            return

        self._thread = QThread(self)
        self._worker = _AnalysisWorker()

        self._worker.setup(task_type, algorithm, data, context)
        self._worker.moveToThread(self._thread)

        # 连接信号
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.progress.connect(self.progress_updated.emit)
        self._worker.error.connect(self._on_worker_error)
        self._worker.finished.connect(self._cleanup_thread)

        self._thread.start()

    def _on_worker_finished(self, result: dict) -> None:
        """工作器完成回调"""
        task_type = result.get("_task_type", "")

        if task_type == "clustering":
            self.clustering_finished.emit(result)
        else:
            self.detection_finished.emit(result)

    def _on_worker_error(self, error_msg: str) -> None:
        """工作器错误回调"""
        logger.error(f"异步分析错误: {error_msg}")
        self.error_occurred.emit(error_msg)
        self.progress_updated.emit(-1)
        self._cleanup_thread()

    def _cleanup_thread(self) -> None:
        """清理工作线程"""
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(3000)
            self._thread.deleteLater()
            self._thread = None
            self._worker = None
