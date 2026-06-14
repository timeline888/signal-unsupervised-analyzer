"""SignalIO 单元测试"""

import os
import tempfile

import numpy as np
import pytest

from core.signal_io import SignalIO
from tests.conftest import generate_sine_wave, generate_multi_channel_signal


class TestSignalIOMat:
    """MAT 文件读取测试"""

    def test_load_mat_scalar_fs_and_column_vector(self):
        """兼容 scipy savemat 常见的标量 fs 和列向量信号"""
        from scipy.io import savemat

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "column_signal.mat")
            original = np.arange(100.0).reshape(-1, 1)
            savemat(filepath, {"x": original, "fs": 1000.0})

            io = SignalIO()
            data, fs, _, meta = io.load_mat(filepath)

            assert data.shape == (1, 100)
            assert fs == 1000.0
            assert meta["mat_variable"] == "x"
            np.testing.assert_array_equal(data[0], original.ravel())

    def test_load_mat_samples_by_channels_transposes(self):
        """MAT 中常见的 (n_samples, n_channels) 数据转为内部通道优先格式"""
        from scipy.io import savemat

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "multi_channel.mat")
            original = np.arange(300.0).reshape(100, 3)
            savemat(filepath, {"acc": original, "Fs": np.array([[2000.0]])})

            io = SignalIO()
            data, fs, _, _ = io.load_mat(filepath)

            assert data.shape == (3, 100)
            assert fs == 2000.0
            np.testing.assert_array_equal(data, original.T)


class TestSignalIOCsv:
    """CSV 读写测试"""

    def test_save_and_load_csv_basic(self):
        """保存再加载 CSV，验证一致性"""
        data = np.array([[1.0, 2.0, 3.0, 4.0, 5.0],
                         [6.0, 7.0, 8.0, 9.0, 10.0]])
        fs = 100.0
        channel_names = ["加速度X", "加速度Y"]

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_basic.csv")
            SignalIO.save_csv(data, filepath, fs=fs, channel_names=channel_names)
            assert os.path.exists(filepath)

            io = SignalIO()
            loaded_data, loaded_fs, loaded_ch_names, meta = io.load_csv(filepath)

            np.testing.assert_array_almost_equal(loaded_data, data)
            assert loaded_fs == fs
            assert meta["format"] == "csv"
            assert meta["has_header"] is True

    def test_save_and_load_csv_no_header(self):
        """无表头 CSV"""
        data = generate_multi_channel_signal(n_channels=2, n_samples=100, fs=500.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_no_header.csv")
            # 直接写入 numpy 数据（无表头）
            np.savetxt(filepath, data.T, delimiter=",", fmt="%.6f")

            io = SignalIO()
            loaded_data, loaded_fs, ch_names, meta = io.load_csv(filepath)
            assert loaded_data.shape == data.shape
            assert meta["has_header"] is False

    def test_save_and_load_csv_no_time(self):
        """不包含时间列的 CSV"""
        data = np.array([[1.0, 2.0, 3.0]])
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_no_time.csv")
            SignalIO.save_csv(data, filepath, fs=1.0, include_time=False)

            io = SignalIO()
            loaded_data, _, _, _ = io.load_csv(filepath)
            np.testing.assert_array_almost_equal(loaded_data, data)

    def test_load_csv_with_sine_wave(self):
        """加载正弦波 CSV"""
        sine = generate_sine_wave(n_samples=500, fs=1000.0, freq=50.0)
        data = sine.reshape(1, -1)
        fs = 1000.0

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "sine_wave.csv")
            SignalIO.save_csv(data, filepath, fs=fs, channel_names=["正弦波"])

            io = SignalIO()
            loaded_data, loaded_fs, ch_names, meta = io.load_csv(filepath)
            assert loaded_data.shape == (1, 500)
            assert loaded_fs == fs
            # 验证数据一致性
            np.testing.assert_array_almost_equal(loaded_data[0], sine)

    def test_load_csv_with_time_column(self):
        """包含 time 列的 CSV"""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_time_col.csv")
            n = 100
            t = np.arange(n) / 100.0
            signal = np.sin(2 * np.pi * 10 * t)
            # 写入含 time 列的表头
            import pandas as pd
            df = pd.DataFrame({"time": t, "signal": signal})
            df.to_csv(filepath, index=False)

            io = SignalIO()
            loaded_data, loaded_fs, ch_names, meta = io.load_csv(filepath)
            assert loaded_data.ndim == 2
            assert abs(loaded_fs - 100.0) < 1.0  # 估算 fs ≈ 100
            assert meta["is_time_col"] is True


class TestSignalIOTxt:
    """TXT 读写测试"""

    def test_save_and_load_txt_comma(self):
        """逗号分隔 TXT"""
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_comma.txt")
            np.savetxt(filepath, data.T, delimiter=",", fmt="%.6f")

            io = SignalIO()
            loaded_data, loaded_fs, ch_names, meta = io.load_txt(filepath)
            np.testing.assert_array_almost_equal(loaded_data, data)
            assert meta["format"] == "txt"

    def test_load_txt_space_separated(self):
        """空格分隔 TXT"""
        data = generate_multi_channel_signal(n_channels=2, n_samples=200, fs=500.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_space.txt")
            np.savetxt(filepath, data.T, delimiter=" ", fmt="%.6f")

            io = SignalIO()
            loaded_data, loaded_fs, ch_names, meta = io.load_txt(filepath)
            assert loaded_data.shape == data.shape

    def test_load_txt_with_time_col(self):
        """包含时间列的 TXT"""
        n = 200
        fs = 500.0
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * 50 * t)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_time.txt")
            arr = np.column_stack([t, signal])
            np.savetxt(filepath, arr, delimiter=",", fmt="%.6f")

            io = SignalIO()
            loaded_data, loaded_fs, ch_names, meta = io.load_txt(filepath)
            assert loaded_data.shape == (1, n)
            # 时间列被检测为均匀递增
            assert abs(loaded_fs - fs) < 1.0
            assert meta["has_time_col"] is True

    def test_load_txt_single_column(self):
        """单列 TXT — 已知边缘情况: 单列递增数据可能被误识别为时间列"""
        signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_single.txt")
            np.savetxt(filepath, signal, fmt="%.6f")

            io = SignalIO()
            loaded_data, loaded_fs, ch_names, meta = io.load_txt(filepath)
            # 单列数据: 源码会检测递增列，但目前 n_samples 应该等于原始数据长度
            assert loaded_data.size == 5
            assert meta["format"] == "txt"


class TestSignalIORoundTrip:
    """读写一致性往返测试"""

    def test_round_trip_multichannel(self):
        """多通道信号往返测试"""
        original = generate_multi_channel_signal(n_channels=3, n_samples=500, fs=2000.0)
        fs = 2000.0
        ch_names = ["加速度X", "加速度Y", "加速度Z"]

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "round_trip.csv")
            SignalIO.save_csv(original, filepath, fs=fs, channel_names=ch_names)

            io = SignalIO()
            loaded_data, loaded_fs, loaded_ch_names, _ = io.load_csv(filepath)

            np.testing.assert_array_almost_equal(loaded_data, original, decimal=4)
            assert loaded_fs == fs

    def test_round_trip_fault_signal(self):
        """故障信号往返测试"""
        from tests.conftest import generate_bearing_fault_signal
        original = generate_bearing_fault_signal(n_samples=2000, fs=10000.0)
        data = original.reshape(1, -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "fault_round_trip.csv")
            SignalIO.save_csv(data, filepath, fs=10000.0,
                              channel_names=["振动信号"])

            io = SignalIO()
            loaded_data, loaded_fs, _, _ = io.load_csv(filepath)
            np.testing.assert_array_almost_equal(loaded_data[0], original, decimal=4)
