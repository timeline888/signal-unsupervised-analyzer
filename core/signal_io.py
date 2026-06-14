"""信号文件 I/O 模块

支持 .mat (v5/v7.3), .csv, .txt 格式的读取与写入。
"""

import logging
import os
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SignalIO:
    """信号文件读写器

    支持格式:
        - .mat (MATLAB v5 和 v7.3)
        - .csv (逗号分隔)
        - .txt (空格/逗号分隔纯数值)
    """

    def load_mat(
        self, filepath: str
    ) -> tuple[np.ndarray, float, list[str] | None, dict]:
        """加载 .mat 文件

        支持 v5 格式（scipy.io.loadmat）和 v7.3 格式（h5py）。
        自动探测包含最大数值数组的变量名。

        Args:
            filepath: .mat 文件路径

        Returns:
            (data, fs, channel_names, metadata) 元组
        """
        from scipy.io import loadmat

        try:
            mat_data = loadmat(filepath)
        except NotImplementedError:
            # v7.3 格式
            mat_data = self._load_mat_v73(filepath)

        # 过滤出数值数组变量
        arrays: dict[str, np.ndarray] = {}
        for key, value in mat_data.items():
            if key.startswith("__") or not isinstance(value, np.ndarray):
                continue
            if value.dtype.kind not in ("f", "i", "u"):
                continue
            if value.ndim not in (1, 2):
                continue
            if value.size < 2:
                continue
            arrays[key] = value

        if not arrays:
            raise ValueError(f".mat 文件中未找到有效的数值数组: {filepath}")

        # 选择有效样本数最多的变量作为主数据，再统一成 (n_channels, n_samples)
        main_key = max(arrays, key=lambda k: np.asarray(arrays[k]).size)
        data = self._normalize_mat_signal_array(arrays[main_key])

        # 尝试获取采样率
        fs = self._extract_scalar(mat_data, ("fs", "Fs", "sampling_rate"), 1.0)

        # 尝试获取通道名称
        ch_names_raw = mat_data.get("channel_names", mat_data.get("ch_names", None))
        if ch_names_raw is not None and isinstance(ch_names_raw, np.ndarray):
            ch_names = [str(cn.flat[0]) if hasattr(cn, 'flat') else str(cn) for cn in ch_names_raw.flat]
        else:
            ch_names = None

        metadata: dict[str, Any] = {
            "source": os.path.basename(filepath),
            "format": "mat",
            "mat_variable": main_key,
        }

        logger.info(f"加载 .mat 文件: {filepath}，变量: {main_key}，形状: {data.shape}")
        return data, fs, ch_names, metadata

    @staticmethod
    def _extract_scalar(mapping: dict, keys: tuple[str, ...], default: float) -> float:
        """从 MATLAB 字典中提取标量值，兼容 scipy/h5py 的 ndarray 包装。"""
        for key in keys:
            if key not in mapping:
                continue
            arr = np.asarray(mapping[key]).squeeze()
            if arr.size == 1:
                return float(arr.reshape(-1)[0])
        return float(default)

    @staticmethod
    def _normalize_mat_signal_array(data: np.ndarray) -> np.ndarray:
        """将 MATLAB 数组规范成 (n_channels, n_samples)。"""
        arr = np.asarray(data)
        if arr.ndim == 1:
            return arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"MAT 数组维度必须为 1 或 2，当前维度: {arr.ndim}")

        rows, cols = arr.shape
        if rows == 1 or cols == 1:
            return arr.reshape(1, -1)

        # MATLAB/CSV 常见形式是 (n_samples, n_channels)，当列数明显更少时转置。
        if rows > cols and cols <= 16:
            return arr.T
        return arr

    def _load_mat_v73(self, filepath: str) -> dict[str, np.ndarray]:
        """加载 MATLAB v7.3 格式文件 (HDF5)"""
        import h5py

        result: dict[str, np.ndarray] = {}
        with h5py.File(filepath, "r") as f:
            for key in f.keys():
                try:
                    arr = np.array(f[key])
                    if arr.ndim <= 2:
                        # HDF5 存储可能是转置的
                        if arr.ndim == 2 and arr.shape[1] > arr.shape[0]:
                            pass  # 保持原样
                        result[key] = arr
                except Exception:
                    continue
        return result

    def load_csv(
        self, filepath: str
    ) -> tuple[np.ndarray, float, list[str] | None, dict]:
        """加载 CSV 文件

        自动识别是否有表头行（单次读取）。

        Args:
            filepath: CSV 文件路径

        Returns:
            (data, fs, channel_names, metadata) 元组
        """
        # 轻量检测：仅读取列名判断是否有表头（避免大文件全量读取两次）
        try:
            header_df = pd.read_csv(filepath, header=0, nrows=5)
            numeric_cols = pd.to_numeric(header_df.columns, errors="coerce")
            has_header = bool(numeric_cols.isna().any())  # 有非数值列名 → 有表头
        except Exception:
            has_header = False

        # 全量读取
        if has_header:
            df = pd.read_csv(filepath, header=0)
        else:
            df = pd.read_csv(filepath, header=None)

        # 检查第一列是否为时间列
        first_col_name = str(df.columns[0]).lower()
        is_time_col = has_header and first_col_name in ("time", "t", "timestamp", "时间")

        if is_time_col:
            time_col = df.iloc[:, 0].values
            data = df.iloc[:, 1:].values.T  # (n_channels, n_samples)
            # 估算采样率
            if len(time_col) >= 2:
                fs = 1.0 / np.mean(np.diff(time_col[:100]))
            else:
                fs = 1.0
            ch_names = list(df.columns[1:]) if has_header else None
        else:
            data = df.values.T  # (n_channels, n_samples)
            fs = 1.0
            ch_names = list(df.columns) if has_header else None

        metadata: dict[str, Any] = {
            "source": os.path.basename(filepath),
            "format": "csv",
            "has_header": has_header,
            "is_time_col": is_time_col,
        }

        logger.info(f"加载 CSV 文件: {filepath}，形状: {data.shape}")
        return data, fs, ch_names, metadata

    def load_txt(
        self, filepath: str
    ) -> tuple[np.ndarray, float, list[str] | None, dict]:
        """加载纯文本文件

        空格或逗号分隔，自动检测。首列可能为时间列。

        Args:
            filepath: 文本文件路径

        Returns:
            (data, fs, channel_names, metadata) 元组
        """
        # 尝试自动检测分隔符
        with open(filepath, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()

        # 检测分隔符
        if "," in first_line:
            delimiter = ","
        else:
            delimiter = None  # 空格分隔

        try:
            arr = np.loadtxt(filepath, delimiter=delimiter)
        except Exception:
            # 尝试用 pandas 读取
            df = pd.read_csv(filepath, sep=delimiter, header=None)
            arr = df.values

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        # 检测首列是否为时间列
        # 条件：
        #   1. 至少有 2 列
        #   2. 第一列单调递增且差值接近常数（变异系数 < 5%）
        #   3. 第一列起始值接近 0（相对于其跨度）
        if arr.shape[1] >= 2:
            first_col = arr[:, 0]
            first_col_diffs = np.diff(first_col)
            diff_mean = np.mean(first_col_diffs)
            diff_std = np.std(first_col_diffs)
            is_monotonic = np.all(first_col_diffs > 0)
            is_uniform = diff_std < 0.05 * diff_mean if diff_mean > 0 else False
            col_span = first_col[-1] - first_col[0]
            starts_near_zero = abs(first_col[0]) < 0.01 * max(col_span, 1e-10)

            if is_monotonic and is_uniform and starts_near_zero:
                # 首列为均匀递增的时间列
                fs = 1.0 / diff_mean
                data = arr[:, 1:].T
                metadata: dict[str, Any] = {
                    "source": os.path.basename(filepath),
                    "format": "txt",
                    "has_time_col": True,
                }
            else:
                data = arr.T
                fs = 1.0
                metadata = {
                    "source": os.path.basename(filepath),
                    "format": "txt",
                    "has_time_col": False,
                }
        else:
            data = arr.T
            fs = 1.0
            metadata = {
                "source": os.path.basename(filepath),
                "format": "txt",
                "has_time_col": False,
            }

        logger.info(f"加载 TXT 文件: {filepath}，形状: {data.shape}")
        return data, fs, None, metadata

    def load_wav(
        self, filepath: str
    ) -> tuple[np.ndarray, float, list[str] | None, dict]:
        """加载 WAV 音频文件
        
        使用 scipy.io.wavfile 读取，支持多通道。
        自动归一化整数格式到 [-1, 1] 范围。
        
        Args:
            filepath: WAV 文件路径
            
        Returns:
            (data, fs, channel_names, metadata) 元组
        """
        from scipy.io import wavfile
        
        fs, data = wavfile.read(filepath)
        
        # 确保为 2D: (n_channels, n_samples)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        elif data.ndim == 2:
            # scipy.io.wavfile 读取多通道数据格式为 (n_samples, n_channels)
            # 需要转置为 (n_channels, n_samples)
            data = data.T
        
        # 归一化到 [-1, 1] (如果是整数格式)
        if data.dtype == np.int16:
            data = data.astype(np.float64) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float64) / 2147483648.0
        elif data.dtype == np.uint8:
            data = (data.astype(np.float64) - 128) / 128.0
        elif data.dtype == np.int8:
            data = data.astype(np.float64) / 128.0
        # float32/float64 无需归一化
        
        # 通道名称
        n_channels = data.shape[0]
        ch_names = [f"通道 {i + 1}" for i in range(n_channels)]
        
        metadata: dict[str, Any] = {
            "source": os.path.basename(filepath),
            "format": "wav",
            "original_dtype": str(data.dtype),
            "original_shape": data.shape,
        }
        
        logger.info(f"加载 WAV 文件: {filepath}，形状: {data.shape}，采样率: {fs}Hz")
        return data, float(fs), ch_names, metadata

    @staticmethod
    def save_csv(data: np.ndarray, filepath: str, fs: float = 1.0,
                 channel_names: list[str] | None = None,
                 include_time: bool = True) -> None:
        """保存信号数据为 CSV 文件

        Args:
            data: 信号数据 (n_channels, n_samples)
            filepath: 输出文件路径
            fs: 采样率
            channel_names: 通道名称
            include_time: 是否包含时间列
        """
        n_channels, n_samples = data.shape

        if include_time:
            time_axis = np.arange(n_samples) / fs
            columns: list[str] = ["time"]
            export_data: dict[str, np.ndarray] = {"time": time_axis}
        else:
            columns = []
            export_data = {}

        for i in range(n_channels):
            name = channel_names[i] if channel_names else f"ch_{i + 1}"
            columns.append(name)
            export_data[name] = data[i, :]

        df = pd.DataFrame(export_data, columns=columns)
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info(f"保存 CSV 文件: {filepath}，形状: {data.shape}")
