"""全局常量定义"""

# 应用信息
APP_NAME = "信号无监督分析工具"
VERSION = "1.0.0"
ORGANIZATION = "SignalAnalysis"

# 支持的文件格式
SUPPORTED_EXTENSIONS = {
    ".mat": "MATLAB 数据文件",
    ".csv": "逗号分隔值文件",
    ".txt": "文本数据文件",
    ".wav": "WAV 音频文件",
}

# 文件过滤器
FILE_FILTERS = (
    "所有支持格式 (*.mat *.csv *.txt *.wav);;"
    "MATLAB 文件 (*.mat);;"
    "CSV 文件 (*.csv);;"
    "文本文件 (*.txt);;"
    "WAV 音频文件 (*.wav)"
)

# 导航栏配置
NAV_ITEMS = [
    {"label": "导入", "tooltip": "导入信号数据文件", "icon": "import"},
    {"label": "预览", "tooltip": "信号波形预览", "icon": "preview"},
    {"label": "分析", "tooltip": "异常检测分析", "icon": "analysis"},
    {"label": "结果", "tooltip": "查看检测结果", "icon": "results"},
    {"label": "聚类", "tooltip": "聚类分析可视化", "icon": "cluster"},
]

# 分析模式
ANALYSIS_MODE = {
    "independent": "独立通道分析",
    "merged": "合并通道分析",
}

# 算法名称映射
DETECTOR_NAMES = {
    "isolation_forest": "孤立森林 (Isolation Forest)",
    "one_class_svm": "单类支持向量机 (One-Class SVM)",
    "autoencoder": "自动编码器 (AutoEncoder)",
    "lof": "局部异常因子 (LOF)",
    "elliptic_envelope": "椭圆包络 (Elliptic Envelope)",
}

CLUSTERER_NAMES = {
    "kmeans": "K-Means 聚类",
    "dbscan": "DBSCAN 聚类",
    "gmm": "高斯混合模型 (GMM)",
}

# 预处理方法
PREPROC_METHODS = {
    "detrend": "去趋势",
    "normalize_minmax": "Min-Max 归一化",
    "normalize_zscore": "Z-Score 标准化",
    "downsample": "降采样",
}

# 频谱图缩放模式
SPECTRUM_SCALE_OPTIONS = [
    ("线性", False, False),
    ("半对数X", True, False),
    ("半对数Y", False, True),
    ("双对数", True, True),
]

# 颜色调色板（用于聚类可视化）
CLUSTER_COLORS = [
    "#4a90d9", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6",
    "#1abc9c", "#e67e22", "#3498db", "#f1c40f", "#e91e63",
]

# 信号统计特征名称
STATISTICAL_FEATURES = [
    "均值", "方差", "标准差", "峰度", "偏度",
    "RMS", "峰值因子", "脉冲因子", "裕度因子",
    "波形因子", "峰值", "最小值", "峰峰值",
]

# FFT 特征名称
FFT_FEATURES = [
    "主导频率", "频谱质心", "频谱带宽",
    "低频能量比", "中频能量比", "高频能量比",
]
