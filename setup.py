"""无监督信号分析工具 - 安装配置"""

from setuptools import setup, find_packages

with open("requirements.txt", "r", encoding="utf-8") as f:
    install_requires = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="signal-unsupervised-analyzer",
    version="1.0.0",
    description="无监督信号异常检测与聚类分析工具",
    author="Signal Analysis Team",
    python_requires=">=3.10",
    packages=find_packages(include=["config", "core", "algorithms", "models", "views", "controllers", "report", "utils", "report.*"]),
    package_data={
        "config": ["defaults.yaml"],
        "report": ["templates/*.html"],
    },
    install_requires=install_requires,
    entry_points={
        "console_scripts": [
            "signal-analyzer=main:main",
        ],
        "signal_analyzer.detectors": [
            "isolation_forest = algorithms.isolation_forest:IsolationForestDetector",
            "one_class_svm = algorithms.one_class_svm:OneClassSVMDetector",
            "autoencoder = algorithms.autoencoder_detector:AutoEncoderDetector",
            "lof = algorithms.lof_detector:LOFDetector",
            "elliptic_envelope = algorithms.elliptic_envelope:EllipticEnvelopeDetector",
        ],
        "signal_analyzer.clusterers": [
            "kmeans = algorithms.kmeans_clusterer:KMeansClusterer",
            "dbscan = algorithms.dbscan_clusterer:DBSCANClusterer",
            "gmm = algorithms.gmm_clusterer:GMMClusterer",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
)
