"""多进程 Worker — 将 CPU/GPU 密集型计算派发到子进程

绕过 GIL，用于 AutoEncoder 训练等耗时操作。
与 AnalysisController 的 QThread Worker 互补：
  - QThread: 轻量 I/O 密集型（sklearn 检测/聚类）
  - MPWorker: 计算密集型（PyTorch 训练 / 大数据处理）
"""

import logging
import multiprocessing as mp
from typing import Any, Callable

from PyQt6.QtCore import QObject, pyqtSignal

logger = logging.getLogger(__name__)


class MPWorker(QObject):
    """多进程工作器 — 信号驱动的进程池

    信号:
        finished(dict): 计算完成，结果字典
        error(str): 错误信息

    Example:
        worker = MPWorker(self)
        worker.finished.connect(handle_result)
        worker.error.connect(handle_error)
        worker.run(task_fn, data, **kwargs)
    """

    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pool: mp.Pool | None = None
        self._max_workers: int = max(1, mp.cpu_count() // 2)

    def run(
        self,
        task_fn: Callable,
        data: Any,
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """异步执行计算任务

        Args:
            task_fn: 计算函数，签名为 fn(data, **kwargs) -> dict
            data: 输入数据
            context: 附加上下文（原样返回）
            **kwargs: 传递给 task_fn 的参数
        """
        ctx = context or {}
        try:
            if self._pool is None:
                self._pool = mp.Pool(processes=self._max_workers)

            result = self._pool.apply_async(
                _mp_wrapper,
                args=(task_fn, data, kwargs),
                callback=lambda r: self._on_result(r, ctx),
                error_callback=self._on_error,
            )

        except Exception as e:
            logger.error(f"MPWorker 启动失败: {e}")
            self.error.emit(str(e))

    def _on_result(self, result: dict, ctx: dict) -> None:
        result.update(ctx)
        self.finished.emit(result)

    def _on_error(self, exc: BaseException) -> None:
        msg = str(exc)
        logger.error(f"MPWorker 子进程错误: {msg}")
        self.error.emit(msg)

    def shutdown(self) -> None:
        """关闭进程池"""
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None
            logger.info("MPWorker 进程池已关闭")


def _mp_wrapper(fn: Callable, data: Any, kwargs: dict) -> dict:
    """多进程安全包装器 — 确保返回可序列化的 dict"""
    import traceback
    try:
        result = fn(data, **kwargs)
        return result if isinstance(result, dict) else {"result": result}
    except Exception:
        return {"error": traceback.format_exc()}


def train_autoencoder_mp(
    data: Any, model_params: dict | None = None, train_params: dict | None = None
) -> dict:
    """在子进程中训练 AutoEncoder（示例任务函数）

    Args:
        data: 训练数据 (numpy array)
        model_params: 模型参数
        train_params: 训练参数

    Returns:
        {"model_state": ..., "threshold": ..., "train_loss": ...}
    """
    import torch
    from algorithms.autoencoder_detector import AutoEncoderDetector

    detector = AutoEncoderDetector(
        hidden_layers=(model_params or {}).get("hidden_layers", [64, 32, 16]),
        epochs=(train_params or {}).get("epochs", 100),
        batch_size=(train_params or {}).get("batch_size", 32),
        learning_rate=(train_params or {}).get("learning_rate", 0.001),
        threshold_percentile=(train_params or {}).get("threshold_percentile", 95),
    )

    detector.fit(data)
    return {
        "threshold": float(detector._threshold),
        "input_dim": detector._input_dim,
        "model_state": {k: v.cpu() for k, v in detector._model.state_dict().items()}
        if detector._model else None,
    }
