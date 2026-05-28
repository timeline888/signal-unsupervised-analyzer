"""pytest 配置与测试数据生成工具"""

import sys
import os

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pytest


# ---- 测试数据生成器 ----

def generate_sine_wave(
    n_samples: int = 1000,
    fs: float = 1000.0,
    freq: float = 50.0,
    amplitude: float = 1.0,
    noise_std: float = 0.05,
) -> np.ndarray:
    """生成带噪声的正弦波信号

    Args:
        n_samples: 样本数
        fs: 采样率
        freq: 信号频率
        amplitude: 振幅
        noise_std: 噪声标准差

    Returns:
        1D ndarray
    """
    t = np.arange(n_samples) / fs
    signal = amplitude * np.sin(2 * np.pi * freq * t)
    noise = np.random.default_rng(42).normal(0, noise_std, n_samples)
    return signal + noise


def generate_bearing_fault_signal(
    n_samples: int = 5000,
    fs: float = 10000.0,
    shaft_freq: float = 30.0,
    fault_freq: float = 120.0,
    amplitude: float = 1.0,
    impulse_amplitude: float = 3.0,
) -> np.ndarray:
    """生成含冲击脉冲的轴承故障模拟信号

    Args:
        n_samples: 样本数
        fs: 采样率
        shaft_freq: 轴频 (Hz)
        fault_freq: 故障特征频率 (Hz)，如 BPFO/BPFI
        amplitude: 基础振幅
        impulse_amplitude: 冲击脉冲振幅

    Returns:
        1D ndarray
    """
    rng = np.random.default_rng(42)
    t = np.arange(n_samples) / fs

    # 基础正弦（轴频谐波）
    signal = amplitude * np.sin(2 * np.pi * shaft_freq * t)
    signal += 0.5 * amplitude * np.sin(2 * np.pi * 2 * shaft_freq * t)

    # 冲击脉冲序列（模拟故障冲击）
    impulse_period = int(fs / fault_freq)
    impulse_train = np.zeros(n_samples)
    for i in range(0, n_samples, impulse_period):
        # 在每个故障周期添加衰减冲击
        decay_len = min(50, n_samples - i)
        decay = np.exp(-np.arange(decay_len) / 10.0)
        impulse_wave = impulse_amplitude * decay * np.sin(2 * np.pi * 3000 * np.arange(decay_len) / fs)
        impulse_train[i:i + decay_len] += impulse_wave

    signal += impulse_train
    signal += rng.normal(0, 0.1, n_samples)

    return signal


def generate_multi_channel_signal(
    n_channels: int = 4,
    n_samples: int = 2000,
    fs: float = 1000.0,
) -> np.ndarray:
    """生成多通道信号

    Args:
        n_channels: 通道数
        n_samples: 每通道样本数
        fs: 采样率

    Returns:
        2D ndarray (n_channels, n_samples)
    """
    rng = np.random.default_rng(42)
    t = np.arange(n_samples) / fs
    channels = []

    for i in range(n_channels):
        freq = 10 * (i + 1)  # 不同频率
        ch = np.sin(2 * np.pi * freq * t) + rng.normal(0, 0.1, n_samples)
        channels.append(ch)

    return np.array(channels)


# ---- Fixtures ----

@pytest.fixture
def sine_signal():
    """1D 正弦波信号 fixture"""
    return generate_sine_wave(n_samples=2000, fs=1000.0, freq=50.0)


@pytest.fixture
def fault_signal():
    """轴承故障信号 fixture"""
    return generate_bearing_fault_signal(n_samples=5000, fs=10000.0)


@pytest.fixture
def multi_channel_data():
    """多通道数据 fixture"""
    return generate_multi_channel_signal(n_channels=4, n_samples=2000, fs=1000.0)


@pytest.fixture
def random_features():
    """随机特征矩阵 fixture"""
    rng = np.random.default_rng(42)
    return rng.normal(0, 1, (200, 10))
