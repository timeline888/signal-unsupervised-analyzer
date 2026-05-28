"""Preprocessor 单元测试"""

import numpy as np
import pytest

from core.preprocessing import Preprocessor
from tests.conftest import generate_sine_wave, generate_multi_channel_signal


class TestDetrend:
    """去趋势测试"""

    def test_detrend_linear_1d(self):
        """1D 线性去趋势"""
        t = np.arange(100)
        data = 2.0 * t + np.sin(t * 0.1)  # 线性趋势 + 正弦
        result = Preprocessor.detrend(data, method="linear")
        # 去趋势后均值应接近 0
        assert abs(np.mean(result)) < 1e-10

    def test_detrend_linear_2d(self):
        """2D 线性去趋势"""
        data = generate_multi_channel_signal(n_channels=3, n_samples=500, fs=500.0)
        result = Preprocessor.detrend(data, method="linear")
        assert result.shape == data.shape
        # 每通道均值应接近 0
        for i in range(result.shape[0]):
            assert abs(np.mean(result[i])) < 1e-10

    def test_detrend_constant_1d(self):
        """1D 常数去趋势"""
        data = np.array([5.0, 6.0, 4.0, 5.0, 6.0])
        result = Preprocessor.detrend(data, method="constant")
        expected = data - np.mean(data)
        np.testing.assert_array_almost_equal(result, expected)

    def test_detrend_constant_2d(self):
        """2D 常数去趋势"""
        data = np.array([[5.0, 6.0, 4.0], [10.0, 11.0, 9.0]])
        result = Preprocessor.detrend(data, method="constant")
        np.testing.assert_array_almost_equal(result[0], data[0] - np.mean(data[0]))
        np.testing.assert_array_almost_equal(result[1], data[1] - np.mean(data[1]))

    def test_detrend_preserves_shape_1d(self):
        """1D 去趋势保持形状"""
        data = np.arange(100, dtype=float)
        result = Preprocessor.detrend(data)
        assert result.shape == data.shape


class TestNormalize:
    """归一化测试"""

    def test_normalize_minmax_1d(self):
        """1D Min-Max 归一化"""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = Preprocessor.normalize(data, method="minmax")
        np.testing.assert_array_almost_equal(result, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))

    def test_normalize_minmax_2d(self):
        """2D Min-Max 归一化"""
        data = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
        result = Preprocessor.normalize(data, method="minmax")
        assert result.shape == data.shape
        np.testing.assert_array_almost_equal(result[0], np.array([0.0, 0.5, 1.0]))
        np.testing.assert_array_almost_equal(result[1], np.array([0.0, 0.5, 1.0]))

    def test_normalize_zscore_1d(self):
        """1D Z-Score 标准化（使用样本标准差 ddof=1）"""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = Preprocessor.normalize(data, method="zscore")
        assert abs(np.mean(result)) < 1e-10
        assert abs(np.std(result, ddof=1) - 1.0) < 1e-10

    def test_normalize_zscore_2d(self):
        """2D Z-Score 标准化"""
        data = generate_multi_channel_signal(n_channels=3, n_samples=500, fs=500.0)
        result = Preprocessor.normalize(data, method="zscore")
        for i in range(result.shape[0]):
            assert abs(np.mean(result[i])) < 1e-10
            assert abs(np.std(result[i], ddof=1) - 1.0) < 1e-10

    def test_normalize_constant_signal(self):
        """常数信号归一化（避免除零）"""
        data = np.array([5.0, 5.0, 5.0])
        result_minmax = Preprocessor.normalize(data, method="minmax")
        result_zscore = Preprocessor.normalize(data, method="zscore")
        np.testing.assert_array_equal(result_minmax, np.array([0.0, 0.0, 0.0]))
        np.testing.assert_array_equal(result_zscore, np.array([0.0, 0.0, 0.0]))

    def test_normalize_default_method(self):
        """默认归一化方法为 minmax"""
        data = np.array([1.0, 3.0, 5.0])
        result = Preprocessor.normalize(data)
        np.testing.assert_array_almost_equal(result, np.array([0.0, 0.5, 1.0]))

    def test_normalize_preserves_shape_1d(self):
        """1D 归一化保持形状"""
        data = np.random.default_rng(42).normal(0, 1, 100)
        for method in ("minmax", "zscore"):
            result = Preprocessor.normalize(data, method=method)
            assert result.shape == data.shape
            assert result.ndim == 1


class TestDownsample:
    """降采样测试"""

    def test_downsample_basic(self):
        """基本降采样"""
        data = np.arange(1000, dtype=float)
        result = Preprocessor.downsample(data, factor=2)
        assert len(result) < len(data)
        assert result.ndim == 1

    def test_downsample_factor_1(self):
        """factor=1 不降采样"""
        data = np.arange(100, dtype=float)
        result = Preprocessor.downsample(data, factor=1)
        np.testing.assert_array_equal(result, data)

    def test_downsample_factor_0(self):
        """factor<=1 返回副本"""
        data = np.arange(100, dtype=float)
        result = Preprocessor.downsample(data, factor=0)
        np.testing.assert_array_equal(result, data)

    def test_downsample_2d(self):
        """2D 降采样"""
        data = generate_multi_channel_signal(n_channels=2, n_samples=1000, fs=1000.0)
        result = Preprocessor.downsample(data, factor=4)
        assert result.shape[0] == data.shape[0]
        assert result.shape[1] < data.shape[1]

    def test_downsample_large_factor(self):
        """过大降采样因子，回退到简单采样"""
        data = np.arange(1000, dtype=float).reshape(1, -1)
        result = Preprocessor.downsample(data, factor=200)
        assert result.shape[1] <= 5  # 应该很少样本


class TestPipeline:
    """管道测试"""

    def test_pipeline_basic(self):
        """基本管道执行"""
        data = np.arange(100.0)
        steps = [
            {"method": "detrend", "params": {"method": "linear"}},
            {"method": "normalize_minmax"},
        ]
        result = Preprocessor.pipeline(data, steps)
        assert result.shape == data.shape
        # 归一化后应在 [0, 1]
        assert np.min(result) >= -1e-10
        assert np.max(result) <= 1.0 + 1e-10

    def test_pipeline_full(self):
        """完整管道：去趋势 + zscore + 降采样"""
        data = generate_sine_wave(n_samples=2000, fs=1000.0, freq=50.0)
        steps = [
            {"method": "detrend", "params": {"method": "linear"}},
            {"method": "normalize_zscore"},
            {"method": "downsample", "params": {"factor": 2}},
        ]
        result = Preprocessor.pipeline(data, steps)
        assert result.ndim == 1
        assert len(result) < len(data)

    def test_pipeline_2d(self):
        """2D 管道"""
        data = generate_multi_channel_signal(n_channels=2, n_samples=1000, fs=500.0)
        steps = [
            {"method": "normalize", "params": {"method": "minmax"}},
            {"method": "downsample", "params": {"factor": 2}},
        ]
        result = Preprocessor.pipeline(data, steps)
        assert result.shape[0] == data.shape[0]
        assert result.shape[1] < data.shape[1]

    def test_pipeline_unknown_step(self):
        """未知步骤被跳过"""
        data = np.array([1.0, 2.0, 3.0])
        result = Preprocessor.pipeline(data, [
            {"method": "unknown_method"},
            {"method": "normalize_minmax"},
        ])
        assert result.shape == data.shape

    def test_pipeline_no_steps(self):
        """空步骤列表"""
        data = np.array([1.0, 2.0, 3.0])
        result = Preprocessor.pipeline(data, [])
        np.testing.assert_array_equal(result, data)

    def test_pipeline_does_not_modify_original(self):
        """管道不修改原始数据"""
        data = np.array([10.0, 20.0, 30.0])
        original = data.copy()
        Preprocessor.pipeline(data, [
            {"method": "detrend"},
            {"method": "normalize_minmax"},
        ])
        np.testing.assert_array_equal(data, original)
