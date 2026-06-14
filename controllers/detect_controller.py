"""异常检测功能控制器"""

import copy
import logging

import numpy as np
from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QMessageBox

from views.main_window import MainWindow
from views.param_panel import ParamPanel

logger = logging.getLogger(__name__)

# 检测器注册表
_DETECTOR_REGISTRY = None  # 由 AppController 注入


class DetectController(QObject):
    """负责异常检测全流程：参数合并 → 创建检测器 → 异步执行 → 结果处理"""

    def __init__(self, main_window: MainWindow, models: dict, parent: QObject) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._settings = models["settings"]
        self._analysis_model = models["analysis"]
        self._project_model = models["project"]
        self._feature_extractor = models["feature_extractor"]
        self._analysis_controller = models["analysis_controller"]
        self._param_panel: ParamPanel = models["param_panel"]
        self._import_ctrl = models["import_controller"]

        # 连接本域信号
        toolbar = main_window.toolbar_view
        toolbar.detect_requested.connect(self.run_detection)

        self._current_results: dict = {}

    @property
    def current_results(self) -> dict:
        return self._current_results

    def run_detection(self, algorithm: str) -> None:
        if not self._analysis_model.signals:
            QMessageBox.information(self._mw, "提示", "请先导入信号文件")
            return

        # ★ 清除时域图上的旧异常标注，避免跨分析类型残留
        self._mw.preview_view.clear_anomaly_regions()

        signal_data = self._import_ctrl.get_active_signal()
        if signal_data is None:
            return

        channel_idx = self._import_ctrl.get_active_channel()

        algo_params = copy.deepcopy(self._settings.get_algorithm_params(algorithm))
        panel_params = self._param_panel.get_current_params()
        valid_keys = set(
            ParamPanel._ALGORITHM_PARAMS.get("detector", {}).get(algorithm, {}).keys()
        )
        filtered = {k: v for k, v in panel_params.items() if k in valid_keys}
        algo_params.update(filtered)

        detector_cls = _DETECTOR_REGISTRY.get(algorithm) if _DETECTOR_REGISTRY else None
        if detector_cls is None:
            raise ValueError(f"未知检测算法: {algorithm}")
        detector = detector_cls(**algo_params)

        data = signal_data.get_channel(channel_idx)
        features = self._feature_extractor.extract_all(data, signal_data.fs)

        self._mw.status_bar.show_message(f"正在执行 {algorithm} 异常检测...")
        self._mw.status_bar.set_progress(0)

        self._analysis_controller.run_detection_async(detector, features, {
            "algorithm": algorithm,
            "signal_data": signal_data,
            "channel_idx": channel_idx,
            "window_size": self._feature_extractor._window_size,
            "step": max(1, int(self._feature_extractor._window_size * (1 - self._feature_extractor._overlap_ratio))),
            "features": features,
            "feature_keys": self._feature_extractor.enabled_features,
        })

    def handle_result(self, result: dict) -> None:
        try:
            labels = np.asarray(result.get("labels", np.array([])), dtype=int)
            scores = np.asarray(result.get("scores", np.array([])), dtype=float)
            algorithm = result.get("algorithm", "unknown")
            signal_data = result.get("signal_data")
            channel_idx = result.get("channel_idx", 0)
            window_size = result.get("window_size", 1024)
            step = result.get("step", 512)

            if signal_data is None:
                return
            if scores.shape[0] != labels.shape[0]:
                scores = labels.astype(float)

            n_samples = signal_data.n_samples
            point_labels = np.zeros(n_samples, dtype=int)
            point_scores = np.zeros(n_samples, dtype=float)
            point_counts = np.zeros(n_samples, dtype=int)

            for i, (lbl, scr) in enumerate(zip(labels, scores)):
                w_start = i * step
                w_end = min(w_start + window_size, n_samples)
                point_labels[w_start:w_end] += lbl
                point_scores[w_start:w_end] += scr
                point_counts[w_start:w_end] += 1

            pc_safe = np.maximum(point_counts, 1)
            point_labels = (point_labels >= (pc_safe + 1) // 2).astype(int)
            point_scores = point_scores / pc_safe
            anomaly_indices = np.where(point_labels == 1)[0]

            signal_id = signal_data.metadata.get("source", "signal_1")
            detection_result = {
                "labels": point_labels, "scores": point_scores,
                "algorithm": algorithm, "params": result.get("params", {}),
            }
            self._analysis_model.set_detection_result(signal_id, channel_idx, detection_result)
            self._current_results[signal_id] = {channel_idx: detection_result}

            self._mw.result_view.update_results({
                "labels": point_labels, "scores": point_scores,
                "algorithm": algorithm, "time_axis": signal_data.time_axis,
                "channel_names": signal_data.channel_names, "channel_idx": channel_idx,
            })

            # ★ 用窗口级别标签直接合并异常区间，避免点级别碎片化产生大量竖线
            # 窗口重叠 50% 导致相邻异常窗口的覆盖范围连续，
            # 点级别合并时即使很小的正常间隙（512点=10.7ms）也会分割区间
            window_intervals: list[tuple[int, int]] = []
            start_win: int | None = None
            for i, lbl in enumerate(labels):
                if lbl != 0:  # 异常（兼容 1/-1 等标记）
                    if start_win is None:
                        start_win = i
                else:
                    if start_win is not None:
                        window_intervals.append((start_win, i))
                        start_win = None
            if start_win is not None:
                window_intervals.append((start_win, len(labels)))

            intervals: list[tuple[float, float]] = []
            for start_win, end_win in window_intervals:
                t_start = start_win * step / signal_data.fs
                t_end = min(end_win * step + window_size, n_samples) / signal_data.fs
                intervals.append((t_start, t_end))

            # 合并间隔 < 200ms 的区间（避免过于碎片化）
            merged: list[tuple[float, float]] = []
            for start, end in intervals:
                if merged and start - merged[-1][1] < 0.2:
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((start, end))
            intervals = merged

            if len(intervals) > 0:
                self._mw.preview_view.add_anomaly_regions(intervals)

            self._mw.status_bar.show_message(
                f"检测完成: 发现 {len(anomaly_indices)} 个异常点 / {n_samples} 总点", 5000
            )
            self._mw.status_bar.set_progress(None)
            self._mw.analysis_view.update_detection_state(
                done=True, n_anomalies=int(len(anomaly_indices)), algorithm=algorithm
            )
            self._mw.nav_bar.set_current_index(3)

            self._project_model.add_history("异常检测", {
                "algorithm": algorithm, "n_anomalies": int(len(anomaly_indices)),
            })
            logger.info(f"异常检测完成: {algorithm}, 异常点: {len(anomaly_indices)}")

        except Exception as e:
            logger.error(f"处理检测结果失败: {e}")
            self._mw.status_bar.show_message(f"处理结果失败: {e}")
            self._mw.status_bar.set_progress(None)

    @staticmethod
    def _merge_intervals(indices: np.ndarray, fs: float,
                         gap_tolerance: int = 0) -> list[tuple[float, float]]:
        """合并异常索引为连续区间

        Args:
            indices: 异常点索引数组（已排序）
            fs: 采样率 (Hz)
            gap_tolerance: 允许合并的最大间隔（点数）。
                例如 gap_tolerance=480 表示间隔 ≤480 点的异常区域合并为一个区间。
                默认 0 表示只合并严格连续的点。

        Returns:
            区间列表 [(start_sec, end_sec), ...]
        """
        if len(indices) == 0:
            return []
        # ★ 默认 gap_tolerance = fs // 5（约 200ms 的间隔容差）
        # 窗口重叠导致点级别的"纯正常"间隙宽度为 512 点(10.7ms)的倍数，
        # 10ms 容差无法桥接，会产生大量竖线。200ms 可将相邻异常区域合并为可见块。
        if gap_tolerance <= 0:
            gap_tolerance = max(1, int(fs / 5))

        intervals = []
        start_idx = indices[0]
        prev_idx = indices[0]
        for idx in indices[1:]:
            if idx > prev_idx + gap_tolerance:
                intervals.append((start_idx / fs, (prev_idx + 1) / fs))
                start_idx = idx
            prev_idx = idx
        intervals.append((start_idx / fs, (prev_idx + 1) / fs))
        return intervals
