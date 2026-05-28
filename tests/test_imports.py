"""Import 完整性测试 — 验证所有非 GUI 模块可正常导入"""

import sys
import os

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pytest


class TestCoreImports:
    """core/ 包导入测试"""

    def test_import_signal_data(self):
        """导入 SignalData"""
        from core.signal_data import SignalData
        assert SignalData is not None

    def test_import_signal_io(self):
        """导入 SignalIO"""
        from core.signal_io import SignalIO
        assert SignalIO is not None

    def test_import_preprocessing(self):
        """导入 Preprocessor"""
        from core.preprocessing import Preprocessor
        assert Preprocessor is not None


class TestAlgorithmImports:
    """algorithms/ 包导入测试"""

    def test_import_feature_extractor(self):
        """导入 FeatureExtractor"""
        from algorithms.feature_extractor import FeatureExtractor
        assert FeatureExtractor is not None

    def test_import_base_detector(self):
        """导入 BaseDetector"""
        from algorithms.base_detector import BaseDetector
        assert BaseDetector is not None

    def test_import_base_clusterer(self):
        """导入 BaseClusterer"""
        from algorithms.base_clusterer import BaseClusterer
        assert BaseClusterer is not None

    def test_import_isolation_forest(self):
        """导入 IsolationForestDetector"""
        from algorithms.isolation_forest import IsolationForestDetector
        assert IsolationForestDetector is not None

    def test_import_one_class_svm(self):
        """导入 OneClassSVMDetector"""
        from algorithms.one_class_svm import OneClassSVMDetector
        assert OneClassSVMDetector is not None

    def test_import_kmeans_clusterer(self):
        """导入 KMeansClusterer"""
        from algorithms.kmeans_clusterer import KMeansClusterer
        assert KMeansClusterer is not None

    def test_import_dbscan_clusterer(self):
        """导入 DBSCANClusterer"""
        from algorithms.dbscan_clusterer import DBSCANClusterer
        assert DBSCANClusterer is not None

    def test_import_autoencoder_detector(self):
        """导入 AutoEncoderDetector"""
        from algorithms.autoencoder_detector import AutoEncoderDetector, AutoEncoder
        assert AutoEncoderDetector is not None
        assert AutoEncoder is not None


class TestConfigImports:
    """config/ 包导入测试"""

    def test_import_settings(self):
        """导入 Settings"""
        from config.settings import Settings
        assert Settings is not None

    def test_settings_singleton(self):
        """Settings 单例模式"""
        from config.settings import Settings
        s1 = Settings()
        s2 = Settings()
        assert s1 is s2

    def test_settings_load_yaml(self):
        """Settings 加载 YAML"""
        from config.settings import Settings
        # 创建新实例（重置）
        Settings._instance = None
        Settings._initialized = False
        s = Settings()
        s.load()
        data = s.get_all()
        assert "app" in data
        assert data["app"]["name"] == "信号无监督分析工具"

    def test_settings_get_with_default(self):
        """Settings.get 默认值"""
        from config.settings import Settings
        Settings._instance = None
        Settings._initialized = False
        s = Settings()
        s.load()
        assert s.get("nonexistent.key", "default_value") == "default_value"

    def test_settings_get_nested(self):
        """Settings.get 嵌套键"""
        from config.settings import Settings
        Settings._instance = None
        Settings._initialized = False
        s = Settings()
        s.load()
        assert s.get("algorithms.isolation_forest.n_estimators") == 100

    def test_settings_set(self):
        """Settings.set 设置值"""
        from config.settings import Settings
        Settings._instance = None
        Settings._initialized = False
        s = Settings()
        s.load()
        s.set("test.key", "value")
        assert s.get("test.key") == "value"

    def test_settings_get_algorithm_params(self):
        """获取算法参数"""
        from config.settings import Settings
        Settings._instance = None
        Settings._initialized = False
        s = Settings()
        s.load()
        params = s.get_algorithm_params("kmeans")
        assert params["n_clusters"] == 3


class TestUtilsImports:
    """utils/ 包导入测试"""

    def test_import_constants(self):
        """导入 constants"""
        from utils import constants
        assert constants.APP_NAME == "信号无监督分析工具"
        assert constants.VERSION == "1.0.0"

    def test_import_i18n(self):
        """导入 i18n"""
        from utils.i18n import _, set_language, get_language, add_translation
        assert _("测试") == "测试"
        assert get_language() == "zh_CN"

    def test_i18n_format(self):
        """i18n 格式化"""
        from utils.i18n import _
        result = _("共 {count} 个文件", count=5)
        assert result == "共 5 个文件"

    def test_add_translation(self):
        """添加翻译"""
        from utils.i18n import add_translation, set_language, _
        add_translation("en_US", "你好", "Hello")
        set_language("en_US")
        assert _("你好") == "Hello"
        set_language("zh_CN")  # 恢复

    def test_import_logger(self):
        """导入 logger"""
        from utils.logger import setup_logging, get_logger
        logger = get_logger("test")
        assert logger is not None


class TestReportImports:
    """report/ 包导入测试"""

    def test_import_html_report(self):
        """导入 HtmlReportGenerator"""
        from report.html_report import HtmlReportGenerator
        assert HtmlReportGenerator is not None


class TestDependencyVersions:
    """依赖包版本检查"""

    def test_numpy_version(self):
        """NumPy >= 1.24"""
        import numpy as np
        version = tuple(map(int, np.__version__.split(".")[:2]))
        assert version >= (1, 24)

    def test_scipy_version(self):
        """SciPy >= 1.10"""
        import scipy
        version = tuple(map(int, scipy.__version__.split(".")[:2]))
        assert version >= (1, 10)

    def test_pandas_version(self):
        """Pandas >= 2.0"""
        import pandas as pd
        version = tuple(map(int, pd.__version__.split(".")[:2]))
        assert version >= (2, 0)

    def test_sklearn_version(self):
        """scikit-learn >= 1.3"""
        import sklearn
        version = tuple(map(int, sklearn.__version__.split(".")[:2]))
        assert version >= (1, 3)

    def test_torch_available(self):
        """PyTorch 可用"""
        import torch
        assert torch.__version__ is not None

    def test_matplotlib_version(self):
        """Matplotlib >= 3.7"""
        import matplotlib
        version = tuple(map(int, matplotlib.__version__.split(".")[:2]))
        assert version >= (3, 7)

    def test_yaml_available(self):
        """PyYAML 可用"""
        import yaml
        assert yaml.__version__ is not None

    def test_jinja2_available(self):
        """Jinja2 可用"""
        import jinja2
        assert jinja2.__version__ is not None
