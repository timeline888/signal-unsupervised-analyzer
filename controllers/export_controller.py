"""导出控制器"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from models.analysis_model import AnalysisModel

logger = logging.getLogger(__name__)


class ExportController:
    """数据导出控制器

    支持检测结果 CSV 导出和聚类结果 CSV 导出。
    """

    @staticmethod
    def export_detection_csv(model: AnalysisModel, filepath: str) -> None:
        """导出异常检测结果为 CSV

        包含：通道名、时间、异常标签、异常分数

        Args:
            model: 分析模型
            filepath: 导出文件路径
        """
        rows: list[dict] = []

        for signal_id, ch_results in model.detection_results.items():
            for ch_idx, result in ch_results.items():
                labels = result.get("labels")
                scores = result.get("scores")
                if labels is None:
                    continue

                # 通过 signal_id 直接获取信号数据（O(1)）
                signal_data = model.get_signal_by_id(signal_id)

                time_axis = None
                ch_name = f"通道 {ch_idx + 1}"
                if signal_data is not None:
                    time_axis = signal_data.time_axis
                    if ch_idx < signal_data.n_channels:
                        ch_name = signal_data.channel_names[ch_idx]

                n = len(labels)
                for i in range(n):
                    time_val = time_axis[i] if time_axis is not None and i < len(time_axis) else i
                    rows.append({
                        "通道": ch_name,
                        "索引": i,
                        "时间(s)": round(float(time_val), 6),
                        "是否异常": int(labels[i]),
                        "异常分数": round(float(scores[i]), 6) if scores is not None and i < len(scores) else 0.0,
                        "算法": result.get("algorithm", ""),
                    })

        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info(f"检测结果已导出: {filepath}，共 {len(rows)} 行")

    @staticmethod
    def export_cluster_csv(model: AnalysisModel, filepath: str,
                           features: Optional[np.ndarray] = None) -> None:
        """导出聚类结果为 CSV

        包含：窗口索引、聚类标签

        Args:
            model: 分析模型
            filepath: 导出文件路径
            features: 特征矩阵（可选）
        """
        rows: list[dict] = []

        for signal_id, result in model.clustering_results.items():
            labels = result.get("labels")
            if labels is None:
                continue

            for i, label in enumerate(labels):
                rows.append({
                    "窗口索引": i,
                    "聚类标签": int(label),
                    "算法": result.get("algorithm", ""),
                })

        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info(f"聚类结果已导出: {filepath}，共 {len(rows)} 行")
