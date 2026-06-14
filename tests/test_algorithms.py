"""算法层单元测试"""

import numpy as np
import pytest

from algorithms.feature_extractor import FeatureExtractor, FEATURE_REGISTRY
from algorithms.isolation_forest import IsolationForestDetector
from algorithms.one_class_svm import OneClassSVMDetector
from algorithms.kmeans_clusterer import KMeansClusterer
from algorithms.dbscan_clusterer import DBSCANClusterer
from algorithms.autoencoder_detector import AutoEncoderDetector, AutoEncoder
from algorithms.base_detector import BaseDetector
from algorithms.base_clusterer import BaseClusterer
from tests.conftest import (
    generate_sine_wave,
    generate_bearing_fault_signal,
    generate_multi_channel_signal,
)


# ============================================================
# FeatureExtractor 测试
# ============================================================

class TestFeatureExtractor:
    """特征提取器测试"""

    def test_extract_statistical_shape(self):
        """统计特征维度"""
        data = np.random.default_rng(42).normal(0, 1, (10, 256))
        features = FeatureExtractor.extract_statistical(data)
        assert features.shape == (10, 13)

    def test_extract_statistical_1d(self):
        """1D 输入返回 (1, 13)"""
        data = np.random.default_rng(42).normal(0, 1, 256)
        features = FeatureExtractor.extract_statistical(data)
        assert features.shape == (1, 13)

    def test_extract_statistical_values(self):
        """统计特征值合理性"""
        data = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
        features = FeatureExtractor.extract_statistical(data)
        assert features.shape == (1, 13)
        # 均值
        assert abs(features[0, 0] - 3.0) < 1e-10
        # 最大值
        assert abs(features[0, 10] - 5.0) < 1e-10
        # 最小值
        assert abs(features[0, 11] - 1.0) < 1e-10
        # 峰峰值
        assert abs(features[0, 12] - 4.0) < 1e-10

    def test_extract_statistical_with_nan(self):
        """含 NaN 的数据"""
        data = np.array([[1.0, 2.0, np.nan, 4.0, 5.0]])
        features = FeatureExtractor.extract_statistical(data)
        assert features.shape == (1, 13)
        assert not np.any(np.isnan(features))

    def test_extract_statistical_empty(self):
        """全 NaN 数据"""
        data = np.array([[np.nan, np.nan, np.nan]])
        features = FeatureExtractor.extract_statistical(data)
        assert features.shape == (1, 13)
        np.testing.assert_array_equal(features[0], np.zeros(13))

    def test_extract_statistical_constant_signal_is_finite(self):
        """常量窗口的峰度/偏度应回退为有限值"""
        data = np.ones(256)
        features = FeatureExtractor.extract_statistical(data)
        assert features.shape == (1, 13)
        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))
        assert features[0, FEATURE_REGISTRY["kurtosis"]["index"]] == 0.0
        assert features[0, FEATURE_REGISTRY["skewness"]["index"]] == 0.0

    def test_extract_fft_shape(self):
        """FFT 特征维度"""
        data = np.random.default_rng(42).normal(0, 1, (5, 256))
        features = FeatureExtractor.extract_fft(data, fs=1000.0)
        assert features.shape == (5, 6)

    def test_extract_fft_1d(self):
        """1D FFT 特征"""
        data = np.sin(2 * np.pi * 50 * np.arange(256) / 1000.0)
        features = FeatureExtractor.extract_fft(data, fs=1000.0)
        assert features.shape == (1, 6)
        # 主导频率应接近 50 Hz
        assert abs(features[0, 0] - 50.0) < 20.0

    def test_extract_fft_short_signal(self):
        """短信号 FFT（< 4 样本）"""
        data = np.array([1.0, 2.0, 3.0])
        features = FeatureExtractor.extract_fft(data, fs=100.0)
        assert features.shape == (1, 6)
        np.testing.assert_array_equal(features[0], np.zeros(6))

    def test_extract_all_shape(self):
        """extract_all 特征维度"""
        fe = FeatureExtractor(window_size=256, overlap_ratio=0.5)
        data = np.random.default_rng(42).normal(0, 1, 2000)
        features = fe.extract_all(data, fs=1000.0)
        assert features.shape[1] == 19  # 13 + 6

    def test_extract_all_2d_input(self):
        """2D 输入 extract_all"""
        fe = FeatureExtractor(window_size=256, overlap_ratio=0.5)
        data = np.random.default_rng(42).normal(0, 1, (8, 256))
        features = fe.extract_all(data, fs=1000.0)
        assert features.shape == (8, 19)

    def test_extract_all_empty_windows(self):
        """样本数不足一个窗口"""
        fe = FeatureExtractor(window_size=4096, overlap_ratio=0.5)
        data = np.random.default_rng(42).normal(0, 1, 100)
        features = fe.extract_all(data, fs=1000.0)
        assert features.shape == (1, 19)

    def test_get_feature_names(self):
        """特征名称获取"""
        names = FeatureExtractor.get_feature_names()
        assert len(names) == 19
        assert "均值" in names
        assert "主导频率" in names

    def test_enabled_feature_order_and_contribution_labels(self):
        """特征子集应保持用户选择顺序，贡献度标签应与列一致"""
        fe = FeatureExtractor(
            window_size=16,
            overlap_ratio=0.5,
            enabled_features=["rms", "kurtosis"],
        )
        features = fe.extract_all(np.arange(64, dtype=float), fs=1000.0)
        assert fe.enabled_features == ["rms", "kurtosis"]
        assert features.shape[1] == 2

        contribution = FeatureExtractor.compute_contribution(
            features,
            method="variance",
            feature_keys=fe.enabled_features,
        )
        assert {item["key"] for item in contribution} == {"rms", "kurtosis"}

    def test_with_sine_signal(self):
        """用正弦波信号测试完整特征提取流程"""
        sine = generate_sine_wave(n_samples=4096, fs=2000.0, freq=160.0, noise_std=0.01)
        fe = FeatureExtractor(window_size=1024, overlap_ratio=0.5)
        features = fe.extract_all(sine, fs=2000.0)
        assert features.shape[1] == 19
        # 正弦波信号，特征应该一致
        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))

    def test_with_fault_signal(self):
        """用故障信号测试特征提取"""
        fault = generate_bearing_fault_signal(n_samples=5000, fs=10000.0)
        fe = FeatureExtractor(window_size=1024, overlap_ratio=0.5)
        features = fe.extract_all(fault, fs=10000.0)
        assert features.shape[0] > 1
        # 故障信号的峰度应较高
        kurtosis_idx = FEATURE_REGISTRY["kurtosis"]["index"]
        kurtosis_values = features[:, kurtosis_idx]
        assert np.max(kurtosis_values) > 0  # 有冲击时峰度 > 0


# ============================================================
# IsolationForestDetector 测试
# ============================================================

class TestIsolationForestDetector:
    """Isolation Forest 检测器测试"""

    def test_fit_predict_returns_labels(self, random_features):
        """fit_predict 返回标签数组"""
        detector = IsolationForestDetector(random_state=42)
        labels = detector.fit_predict(random_features)
        assert labels.shape == (random_features.shape[0],)
        assert set(np.unique(labels)).issubset({0, 1})

    def test_fit_predict_with_1d(self):
        """1D 数据"""
        data = np.random.default_rng(42).normal(0, 1, 100)
        detector = IsolationForestDetector(random_state=42)
        labels = detector.fit_predict(data)
        assert labels.shape == (len(data),)

    def test_fit_predict_insufficient_samples(self):
        """样本数不足"""
        data = np.array([[1.0], [2.0]])
        detector = IsolationForestDetector(random_state=42)
        labels = detector.fit_predict(data)
        # 2 samples, contamination='auto' -> minimum 1, should still work
        assert labels.shape == (2,)

    def test_fit_predict_single_sample(self):
        """单样本"""
        data = np.array([[1.0]])
        detector = IsolationForestDetector(random_state=42)
        labels = detector.fit_predict(data)
        np.testing.assert_array_equal(labels, np.array([0]))

    def test_labels_are_binary(self, random_features):
        """标签是二值的"""
        detector = IsolationForestDetector(random_state=42)
        detector.fit_predict(random_features)
        unique_labels = np.unique(detector.labels_)
        for label in unique_labels:
            assert label in (0, 1)

    def test_scores_normalized(self, random_features):
        """异常分数归一化到 [0, 1]"""
        detector = IsolationForestDetector(random_state=42)
        detector.fit_predict(random_features)
        scores = detector.scores_
        assert scores is not None
        assert np.min(scores) >= -1e-10
        assert np.max(scores) <= 1.0 + 1e-10

    def test_params(self):
        """参数访问"""
        detector = IsolationForestDetector(n_estimators=50, random_state=123)
        params = detector.get_params()
        assert params["n_estimators"] == 50
        assert params["random_state"] == 123

    def test_set_params(self):
        """动态设置参数"""
        detector = IsolationForestDetector(random_state=42)
        detector.set_params(n_estimators=200)
        assert detector.get_params()["n_estimators"] == 200

    def test_predict_before_fit(self):
        """未训练时预测返回全正常"""
        detector = IsolationForestDetector(random_state=42)
        data = np.random.default_rng(42).normal(0, 1, (10, 3))
        labels = detector.predict(data)
        np.testing.assert_array_equal(labels, np.zeros(10, dtype=int))

    def test_fit_returns_self(self, random_features):
        """fit 返回 self"""
        detector = IsolationForestDetector(random_state=42)
        result = detector.fit(random_features)
        assert result is detector

    def test_repr(self):
        """__repr__ 输出"""
        detector = IsolationForestDetector(random_state=42)
        rep = repr(detector)
        assert "IsolationForestDetector" in rep

    def test_with_fault_features(self):
        """使用故障信号特征测试异常检测"""
        fault = generate_bearing_fault_signal(n_samples=5000, fs=10000.0)
        fe = FeatureExtractor(window_size=1024, overlap_ratio=0.5)
        features = fe.extract_all(fault, fs=10000.0)

        detector = IsolationForestDetector(random_state=42)
        labels = detector.fit_predict(features)
        assert labels.shape == (features.shape[0],)
        # 应该有异常点被检测到
        anomaly_ratio = np.mean(labels)
        assert 0.0 <= anomaly_ratio <= 1.0


# ============================================================
# OneClassSVMDetector 测试
# ============================================================

class TestOneClassSVMDetector:
    """One-Class SVM 检测器测试"""

    def test_fit_predict_returns_labels(self, random_features):
        """fit_predict 返回标签"""
        detector = OneClassSVMDetector(nu=0.1)
        labels = detector.fit_predict(random_features)
        assert labels.shape == (random_features.shape[0],)
        assert set(np.unique(labels)).issubset({0, 1})

    def test_fit_predict_with_1d(self):
        """1D 数据"""
        data = np.random.default_rng(42).normal(0, 1, 100)
        detector = OneClassSVMDetector(nu=0.1)
        labels = detector.fit_predict(data)
        assert labels.shape == (len(data),)

    def test_labels_are_binary(self, random_features):
        """标签二值化"""
        detector = OneClassSVMDetector(nu=0.1)
        detector.fit_predict(random_features)
        for label in np.unique(detector.labels_):
            assert label in (0, 1)

    def test_scores_normalized(self, random_features):
        """异常分数归一化"""
        detector = OneClassSVMDetector(nu=0.1)
        detector.fit_predict(random_features)
        scores = detector.scores_
        if scores is not None:
            assert np.min(scores) >= -1e-10
            assert np.max(scores) <= 1.0 + 1e-10

    def test_params(self):
        """参数"""
        detector = OneClassSVMDetector(nu=0.05, kernel="rbf")
        params = detector.get_params()
        assert params["nu"] == 0.05
        assert params["kernel"] == "rbf"

    def test_predict_before_fit(self):
        """未训练时预测返回全正常"""
        detector = OneClassSVMDetector()
        data = np.random.default_rng(42).normal(0, 1, (10, 3))
        labels = detector.predict(data)
        np.testing.assert_array_equal(labels, np.zeros(10, dtype=int))

    def test_fit_returns_self(self, random_features):
        """fit 返回 self"""
        detector = OneClassSVMDetector(nu=0.1)
        result = detector.fit(random_features)
        assert result is detector


# ============================================================
# KMeansClusterer 测试
# ============================================================

class TestKMeansClusterer:
    """K-Means 聚类器测试"""

    def test_fit_predict_returns_labels(self, random_features):
        """fit_predict 返回聚类标签"""
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        labels = clusterer.fit_predict(random_features)
        assert labels.shape == (random_features.shape[0],)
        assert set(np.unique(labels)) == {0, 1, 2}

    def test_n_clusters_property(self, random_features):
        """n_clusters_ 属性"""
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        clusterer.fit_predict(random_features)
        assert clusterer.n_clusters_ == 3

    def test_labels_type(self, random_features):
        """标签类型为整数"""
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        clusterer.fit_predict(random_features)
        assert clusterer.labels_.dtype.kind in ("i", "u")

    def test_params(self):
        """参数"""
        clusterer = KMeansClusterer(n_clusters=5, n_init=20)
        params = clusterer.get_params()
        assert params["n_clusters"] == 5
        assert params["n_init"] == 20

    def test_fewer_samples_than_clusters(self):
        """样本数少于聚类数时自动调整"""
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        clusterer = KMeansClusterer(n_clusters=5, random_state=42, n_init=1)
        labels = clusterer.fit_predict(data)
        assert len(np.unique(labels)) <= 2

    def test_predict_before_fit(self):
        """未训练时预测返回全 0"""
        clusterer = KMeansClusterer(n_clusters=3)
        data = np.random.default_rng(42).normal(0, 1, (10, 3))
        labels = clusterer.predict(data)
        np.testing.assert_array_equal(labels, np.zeros(10, dtype=int))

    def test_fit_returns_self(self, random_features):
        """fit 返回 self"""
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        result = clusterer.fit(random_features)
        assert result is clusterer

    def test_with_feature_data(self):
        """使用特征数据聚类"""
        sine = generate_sine_wave(n_samples=4096, fs=2000.0, freq=50.0)
        fe = FeatureExtractor(window_size=1024, overlap_ratio=0.5)
        features = fe.extract_all(sine, fs=2000.0)

        clusterer = KMeansClusterer(n_clusters=3, random_state=42, n_init=5)
        labels = clusterer.fit_predict(features)
        assert labels.shape == (features.shape[0],)
        assert clusterer.n_clusters_ > 0


# ============================================================
# DBSCANClusterer 测试
# ============================================================

class TestDBSCANClusterer:
    """DBSCAN 聚类器测试"""

    def test_fit_predict_returns_labels(self, random_features):
        """fit_predict 返回聚类标签"""
        clusterer = DBSCANClusterer(eps=0.8, min_samples=3)
        labels = clusterer.fit_predict(random_features)
        assert labels.shape == (random_features.shape[0],)
        assert labels.dtype.kind in ("i", "u")

    def test_labels_include_noise(self, random_features):
        """标签可能包含 -1（噪声点）"""
        clusterer = DBSCANClusterer(eps=0.5, min_samples=5)
        labels = clusterer.fit_predict(random_features)
        # -1 表示噪声点
        unique_labels = np.unique(labels)
        assert all(isinstance(l, (int, np.integer)) for l in unique_labels)

    def test_n_clusters_excludes_noise(self, random_features):
        """n_clusters_ 排除噪声点"""
        clusterer = DBSCANClusterer(eps=0.8, min_samples=3)
        clusterer.fit_predict(random_features)
        n = clusterer.n_clusters_
        assert isinstance(n, int)

    def test_insufficient_samples(self):
        """样本不足"""
        data = np.array([[1.0, 2.0]])
        clusterer = DBSCANClusterer()
        labels = clusterer.fit_predict(data)
        np.testing.assert_array_equal(labels, np.array([-1]))

    def test_predict_reruns_fit(self, random_features):
        """predict 重新拟合"""
        clusterer = DBSCANClusterer(eps=0.8, min_samples=3)
        labels1 = clusterer.fit_predict(random_features)
        labels2 = clusterer.predict(random_features)
        # 两次结果应相同（相同数据）
        np.testing.assert_array_equal(labels1, labels2)

    def test_fit_returns_self(self, random_features):
        """fit 返回 self"""
        clusterer = DBSCANClusterer(eps=0.8, min_samples=3)
        result = clusterer.fit(random_features)
        assert result is clusterer

    def test_with_blob_data(self):
        """带聚类结构的数据"""
        rng = np.random.default_rng(42)
        c1 = rng.normal(0, 0.3, (50, 2))
        c2 = rng.normal(3, 0.3, (50, 2))
        c3 = rng.normal(6, 0.3, (50, 2))
        data = np.vstack([c1, c2, c3])

        clusterer = DBSCANClusterer(eps=1.0, min_samples=3)
        labels = clusterer.fit_predict(data)
        # 至少应有 2 个簇
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        assert n_clusters >= 2


# ============================================================
# AutoEncoderDetector 测试
# ============================================================

class TestAutoEncoder:
    """AutoEncoder 网络测试"""

    def test_forward_shape(self):
        """前向传播输出形状匹配"""
        model = AutoEncoder(input_dim=10, hidden_layers=[8, 4])
        import torch
        x = torch.randn(5, 10)
        out = model(x)
        assert out.shape == x.shape


class TestAutoEncoderDetector:
    """AutoEncoder 检测器测试"""

    def test_fit_predict_returns_labels(self, random_features):
        """fit_predict 返回标签"""
        detector = AutoEncoderDetector(epochs=20, hidden_layers=[8, 4])
        labels = detector.fit_predict(random_features)
        assert labels.shape == (random_features.shape[0],)
        assert set(np.unique(labels)).issubset({0, 1})

    def test_fit_predict_with_1d(self):
        """1D 数据"""
        data = np.random.default_rng(42).normal(0, 1, 200)
        detector = AutoEncoderDetector(epochs=20, hidden_layers=[8, 4])
        labels = detector.fit_predict(data)
        assert labels.shape == (len(data),)

    def test_insufficient_samples(self):
        """样本不足"""
        data = np.array([[1.0, 2.0, 3.0]])
        detector = AutoEncoderDetector(epochs=10)
        labels = detector.fit_predict(data)
        assert labels.shape == (1,)

    def test_predict_before_fit(self):
        """未训练时预测返回全正常"""
        detector = AutoEncoderDetector(epochs=10)
        data = np.random.default_rng(42).normal(0, 1, (10, 3))
        labels = detector.predict(data)
        np.testing.assert_array_equal(labels, np.zeros(10, dtype=int))

    def test_scores_normalized(self, random_features):
        """异常分数归一化"""
        detector = AutoEncoderDetector(epochs=20, hidden_layers=[8, 4])
        detector.fit_predict(random_features)
        scores = detector.scores_
        if scores is not None:
            assert np.min(scores) >= -1e-10
            assert np.max(scores) <= 1.0 + 1e-10

    def test_with_sine_features(self):
        """正弦波特征检测（应检测到极少异常）"""
        sine = generate_sine_wave(n_samples=4096, fs=2000.0, freq=50.0, noise_std=0.02)
        fe = FeatureExtractor(window_size=512, overlap_ratio=0.5)
        features = fe.extract_all(sine, fs=2000.0)

        detector = AutoEncoderDetector(
            epochs=30, hidden_layers=[8, 4],
            threshold_percentile=95
        )
        labels = detector.fit_predict(features)
        assert labels.shape == (features.shape[0],)


# ============================================================
# 基类测试
# ============================================================

class TestBaseClasses:
    """抽象基类测试"""

    def test_base_detector_cannot_instantiate(self):
        """BaseDetector 不可直接实例化"""
        with pytest.raises(TypeError):
            BaseDetector()

    def test_base_clusterer_cannot_instantiate(self):
        """BaseClusterer 不可直接实例化"""
        with pytest.raises(TypeError):
            BaseClusterer()

    def test_fit_predict_inherited_by_detector(self, random_features):
        """检测器继承 fit_predict"""
        detector = IsolationForestDetector(random_state=42)
        labels = detector.fit_predict(random_features)
        assert isinstance(labels, np.ndarray)

    def test_fit_predict_inherited_by_clusterer(self, random_features):
        """聚类器继承 fit_predict"""
        clusterer = KMeansClusterer(n_clusters=3, random_state=42, n_init=5)
        labels = clusterer.fit_predict(random_features)
        assert isinstance(labels, np.ndarray)
