"""SignalData 单元测试"""

import os
import tempfile

import numpy as np
import pytest

from core.signal_data import SignalData
from tests.conftest import generate_sine_wave, generate_multi_channel_signal


class TestSignalDataConstructor:
    """SignalData 构造测试"""

    def test_constructor_1d(self):
        """构造 1D 信号"""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sd = SignalData(data, fs=100.0)
        assert sd.data.shape == (1, 5)
        assert sd.fs == 100.0
        assert sd.n_channels == 1
        assert sd.n_samples == 5
        assert len(sd) == 5

    def test_constructor_2d(self):
        """构造 2D 信号"""
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        sd = SignalData(data, fs=200.0)
        assert sd.data.shape == (2, 3)
        assert sd.fs == 200.0
        assert sd.n_channels == 2
        assert sd.n_samples == 3

    def test_constructor_3d_raises(self):
        """3D 数据应抛出 ValueError"""
        data = np.zeros((2, 3, 4))
        with pytest.raises(ValueError, match="维度"):
            SignalData(data)

    def test_constructor_invalid_dim(self):
        """0D 数据应抛出 ValueError"""
        data = np.array(3.14)
        with pytest.raises(ValueError, match="维度"):
            SignalData(data)

    def test_constructor_default_fs(self):
        """默认采样率应为 1.0"""
        sd = SignalData(np.array([1.0, 2.0, 3.0]))
        assert sd.fs == 1.0

    def test_constructor_fs_as_int(self):
        """整数采样率应转为 float"""
        sd = SignalData(np.array([1.0, 2.0]), fs=100)
        assert isinstance(sd.fs, float)
        assert sd.fs == 100.0


class TestSignalDataProperties:
    """SignalData 属性测试"""

    def test_channel_names_default(self, multi_channel_data):
        """默认通道名自动生成"""
        sd = SignalData(multi_channel_data, fs=1000.0)
        assert sd.channel_names == ["通道 1", "通道 2", "通道 3", "通道 4"]

    def test_channel_names_custom(self):
        """自定义通道名"""
        sd = SignalData(np.ones((2, 100)), fs=100.0,
                        channel_names=["加速度X", "加速度Y"])
        assert sd.channel_names == ["加速度X", "加速度Y"]

    def test_channel_names_partial(self):
        """通道名不足时自动补齐"""
        sd = SignalData(np.ones((3, 100)), fs=100.0,
                        channel_names=["ChA"])
        assert sd.channel_names == ["ChA", "通道 2", "通道 3"]

    def test_time_axis(self):
        """时间轴正确性"""
        sd = SignalData(np.ones((1, 100)), fs=100.0)
        expected = np.arange(100) / 100.0
        np.testing.assert_array_almost_equal(sd.time_axis, expected)

    def test_duration(self):
        """时长计算"""
        sd = SignalData(np.ones((1, 1000)), fs=200.0)
        assert abs(sd.duration - 5.0) < 1e-10

    def test_metadata(self):
        """元数据存储"""
        sd = SignalData(np.array([1.0, 2.0]), metadata={"source": "test.mat"})
        assert sd.metadata == {"source": "test.mat"}

    def test_metadata_default(self):
        """默认元数据为空字典"""
        sd = SignalData(np.array([1.0, 2.0]))
        assert sd.metadata == {}


class TestSignalDataMethods:
    """SignalData 方法测试"""

    def test_get_channel_single(self):
        """单通道获取"""
        sd = SignalData(np.array([[1.0, 2.0, 3.0]]), fs=100.0)
        ch = sd.get_channel(0)
        np.testing.assert_array_equal(ch, np.array([1.0, 2.0, 3.0]))

    def test_get_channel_multi(self, multi_channel_data):
        """多通道获取"""
        sd = SignalData(multi_channel_data, fs=1000.0)
        ch0 = sd.get_channel(0)
        np.testing.assert_array_almost_equal(ch0, multi_channel_data[0, :])

        ch3 = sd.get_channel(3)
        np.testing.assert_array_almost_equal(ch3, multi_channel_data[3, :])

    def test_get_channel_out_of_range(self):
        """通道索引越界"""
        sd = SignalData(np.ones((2, 100)), fs=100.0)
        with pytest.raises(IndexError):
            sd.get_channel(5)
        with pytest.raises(IndexError):
            sd.get_channel(-5)

    def test_get_channel_returns_copy(self):
        """get_channel 返回副本，不影响原始数据"""
        sd = SignalData(np.array([[1.0, 2.0, 3.0]]), fs=100.0)
        ch = sd.get_channel(0)
        ch[0] = 999.0
        assert sd.data[0, 0] == 1.0

    def test_get_segment(self):
        """时间段截取"""
        sd = SignalData(np.ones((1, 1000)), fs=100.0)
        seg = sd.get_segment(2.0, 5.0)
        assert seg.n_samples == 300  # 500 - 200
        assert seg.duration == 3.0
        assert seg.metadata.get("segment") == (2.0, 5.0)

    def test_get_segment_boundary(self):
        """边界截取"""
        sd = SignalData(np.ones((1, 1000)), fs=100.0)
        seg = sd.get_segment(-1.0, 15.0)
        assert seg.n_samples == 1000  # 不应超出范围

    def test_downsample(self):
        """降采样"""
        sd = SignalData(np.ones((1, 1000)), fs=1000.0)
        ds = sd.downsample(2)
        assert ds.n_samples == 500
        assert ds.fs == 500.0
        assert ds.metadata.get("downsample_factor") == 2

    def test_downsample_factor_1(self):
        """factor=1 应返回副本"""
        sd = SignalData(np.ones((1, 100)), fs=100.0)
        ds = sd.downsample(1)
        assert ds.n_samples == 100
        assert ds.fs == 100.0
        # 确认是副本（不同内存地址）
        assert ds.data is not sd.data

    def test_downsample_factor_invalid(self):
        """非法降采样因子"""
        sd = SignalData(np.ones((1, 100)), fs=100.0)
        with pytest.raises(ValueError):
            sd.downsample(0)
        with pytest.raises(ValueError):
            sd.downsample(-1)

    def test_to_dataframe(self):
        """转 DataFrame"""
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        sd = SignalData(data, fs=100.0, channel_names=["A", "B"])
        df = sd.to_dataframe()
        assert list(df.columns) == ["time", "A", "B"]
        assert len(df) == 3
        np.testing.assert_array_equal(df["A"].values, data[0, :])
        np.testing.assert_array_equal(df["B"].values, data[1, :])

    def test_repr(self):
        """__repr__ 输出"""
        sd = SignalData(np.ones((2, 500)), fs=250.0)
        rep = repr(sd)
        assert "SignalData" in rep
        assert "n_channels=2" in rep
        assert "n_samples=500" in rep
        assert "250.0Hz" in rep

    def test_len(self):
        """__len__ 输出"""
        sd = SignalData(np.ones((1, 5000)), fs=1000.0)
        assert len(sd) == 5000


class TestSignalDataLoadFromFile:
    """从文件加载测试"""

    def test_load_from_csv(self):
        """从 CSV 加载"""
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_signal.csv")
            # 使用 SignalIO 保存
            from core.signal_io import SignalIO
            SignalIO.save_csv(data, filepath, fs=100.0,
                              channel_names=["Ch1", "Ch2"])

            sd = SignalData.load_from_file(filepath)
            assert sd.n_channels == 2
            assert sd.n_samples == 3
            assert sd.fs == 100.0

    def test_load_unsupported_format(self):
        """不支持的文件格式"""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.xyz")
            with open(filepath, "w") as f:
                f.write("dummy")
            with pytest.raises(ValueError, match="不支持"):
                SignalData.load_from_file(filepath)

    def test_load_nonexistent_file(self):
        """文件不存在"""
        with pytest.raises(FileNotFoundError):
            SignalData.load_from_file("/nonexistent/path/file.csv")
