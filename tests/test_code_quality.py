"""代码质量检查"""

import os
import ast
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


class TestSyntaxCheck:
    """语法检查"""

    def test_all_python_files_parseable(self):
        """所有 Python 文件语法正确"""
        project_root = _PROJECT_ROOT
        python_files = []

        for root, dirs, files in os.walk(project_root):
            # 跳过 __pycache__ 和 venv
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "venv", ".venv", "env")]
            for f in files:
                if f.endswith(".py"):
                    python_files.append(os.path.join(root, f))

        errors = []
        for filepath in python_files:
            rel_path = os.path.relpath(filepath, project_root)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    source = f.read()
                ast.parse(source, filename=filepath)
            except SyntaxError as e:
                errors.append(f"{rel_path}: {e}")

        if errors:
            raise AssertionError(f"发现语法错误的文件:\n" + "\n".join(errors))

        print(f"已验证 {len(python_files)} 个 Python 文件语法正确")


class TestEncodingCheck:
    """编码检查"""

    def test_files_readable_as_utf8(self):
        """所有 Python 文件可用 UTF-8 读取"""
        project_root = _PROJECT_ROOT
        python_files = []

        for root, dirs, files in os.walk(project_root):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "venv", ".venv", "env")]
            for f in files:
                if f.endswith(".py"):
                    python_files.append(os.path.join(root, f))

        errors = []
        for filepath in python_files:
            rel_path = os.path.relpath(filepath, project_root)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    f.read()
            except UnicodeDecodeError as e:
                errors.append(f"{rel_path}: {e}")

        if errors:
            raise AssertionError(f"编码错误的文件:\n" + "\n".join(errors))

        print(f"已验证 {len(python_files)} 个文件 UTF-8 编码正确")


class TestFileStructure:
    """文件结构检查"""

    def test_core_modules_exist(self):
        """core/ 模块文件存在"""
        core_dir = os.path.join(_PROJECT_ROOT, "core")
        required = ["__init__.py", "signal_data.py", "signal_io.py", "preprocessing.py"]
        for f in required:
            assert os.path.exists(os.path.join(core_dir, f)), f"缺少文件: core/{f}"

    def test_algorithm_modules_exist(self):
        """algorithms/ 模块文件存在"""
        algo_dir = os.path.join(_PROJECT_ROOT, "algorithms")
        required = [
            "__init__.py", "base_detector.py", "base_clusterer.py",
            "feature_extractor.py", "isolation_forest.py", "one_class_svm.py",
            "autoencoder_detector.py", "kmeans_clusterer.py", "dbscan_clusterer.py",
        ]
        for f in required:
            assert os.path.exists(os.path.join(algo_dir, f)), f"缺少文件: algorithms/{f}"

    def test_config_modules_exist(self):
        """config/ 模块文件存在"""
        config_dir = os.path.join(_PROJECT_ROOT, "config")
        required = ["__init__.py", "settings.py", "defaults.yaml"]
        for f in required:
            assert os.path.exists(os.path.join(config_dir, f)), f"缺少文件: config/{f}"

    def test_utils_modules_exist(self):
        """utils/ 模块文件存在"""
        utils_dir = os.path.join(_PROJECT_ROOT, "utils")
        required = ["__init__.py", "constants.py", "i18n.py", "logger.py"]
        for f in required:
            assert os.path.exists(os.path.join(utils_dir, f)), f"缺少文件: utils/{f}"

    def test_report_modules_exist(self):
        """report/ 模块文件存在"""
        report_dir = os.path.join(_PROJECT_ROOT, "report")
        required = ["__init__.py", "html_report.py"]
        for f in required:
            assert os.path.exists(os.path.join(report_dir, f)), f"缺少文件: report/{f}"

    def test_templates_exist(self):
        """模板文件存在"""
        templates_dir = os.path.join(_PROJECT_ROOT, "report", "templates")
        required = ["base.html", "report.html"]
        for f in required:
            assert os.path.exists(os.path.join(templates_dir, f)), f"缺少文件: report/templates/{f}"

    def test_docs_exist(self):
        """文档文件存在"""
        docs_dir = os.path.join(_PROJECT_ROOT, "docs")
        required = ["system_design.md", "class-diagram.mermaid", "sequence-diagram.mermaid"]
        for f in required:
            assert os.path.exists(os.path.join(docs_dir, f)), f"缺少文件: docs/{f}"

    def test_root_files_exist(self):
        """根目录文件存在"""
        required = ["main.py", "setup.py", "requirements.txt"]
        for f in required:
            assert os.path.exists(os.path.join(_PROJECT_ROOT, f)), f"缺少文件: {f}"


class TestMethodSignatures:
    """关键类方法签名检查"""

    def test_signal_data_methods(self):
        """SignalData 方法签名"""
        from core.signal_data import SignalData
        import inspect

        # __init__ 参数
        sig = inspect.signature(SignalData.__init__)
        params = list(sig.parameters.keys())
        assert "data" in params
        assert "fs" in params
        assert "channel_names" in params
        assert "metadata" in params

        # 关键方法存在
        assert hasattr(SignalData, "get_channel")
        assert hasattr(SignalData, "get_segment")
        assert hasattr(SignalData, "downsample")
        assert hasattr(SignalData, "to_dataframe")
        assert hasattr(SignalData, "load_from_file")

    def test_signal_io_methods(self):
        """SignalIO 方法签名"""
        from core.signal_io import SignalIO
        assert hasattr(SignalIO, "load_csv")
        assert hasattr(SignalIO, "load_txt")
        assert hasattr(SignalIO, "load_mat")
        assert hasattr(SignalIO, "save_csv")

    def test_preprocessor_methods(self):
        """Preprocessor 方法签名"""
        from core.preprocessing import Preprocessor
        assert hasattr(Preprocessor, "detrend")
        assert hasattr(Preprocessor, "normalize")
        assert hasattr(Preprocessor, "downsample")
        assert hasattr(Preprocessor, "pipeline")

    def test_feature_extractor_methods(self):
        """FeatureExtractor 方法签名"""
        from algorithms.feature_extractor import FeatureExtractor
        assert hasattr(FeatureExtractor, "extract_statistical")
        assert hasattr(FeatureExtractor, "extract_fft")
        assert hasattr(FeatureExtractor, "extract_all")
        assert hasattr(FeatureExtractor, "get_feature_names")

    def test_detector_methods(self):
        """检测器方法签名"""
        from algorithms.isolation_forest import IsolationForestDetector
        from algorithms.one_class_svm import OneClassSVMDetector
        from algorithms.autoencoder_detector import AutoEncoderDetector

        for DetectorCls in [IsolationForestDetector, OneClassSVMDetector, AutoEncoderDetector]:
            assert hasattr(DetectorCls, "fit")
            assert hasattr(DetectorCls, "predict")
            assert hasattr(DetectorCls, "fit_predict")
            assert hasattr(DetectorCls, "get_params")
            assert hasattr(DetectorCls, "set_params")

    def test_clusterer_methods(self):
        """聚类器方法签名"""
        from algorithms.kmeans_clusterer import KMeansClusterer
        from algorithms.dbscan_clusterer import DBSCANClusterer

        for ClustererCls in [KMeansClusterer, DBSCANClusterer]:
            assert hasattr(ClustererCls, "fit")
            assert hasattr(ClustererCls, "predict")
            assert hasattr(ClustererCls, "fit_predict")
            assert hasattr(ClustererCls, "get_params")
            assert hasattr(ClustererCls, "set_params")
