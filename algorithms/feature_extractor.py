"""信号特征提取器"""

import logging

import numpy as np
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

# ============================================================
# 特征注册表
# ============================================================
FEATURE_REGISTRY: dict[str, dict] = {
    # ---- 时域统计特征 (0-12) ----
    "mean":            {"index": 0,  "name": "均值",       "category": "时域"},
    "variance":        {"index": 1,  "name": "方差",       "category": "时域"},
    "std":             {"index": 2,  "name": "标准差",     "category": "时域"},
    "kurtosis":        {"index": 3,  "name": "峰度",       "category": "时域"},
    "skewness":        {"index": 4,  "name": "偏度",       "category": "时域"},
    "rms":             {"index": 5,  "name": "RMS",        "category": "时域"},
    "crest_factor":    {"index": 6,  "name": "峰值因子",   "category": "时域"},
    "impulse_factor":  {"index": 7,  "name": "脉冲因子",   "category": "时域"},
    "margin_factor":   {"index": 8,  "name": "裕度因子",   "category": "时域"},
    "shape_factor":    {"index": 9,  "name": "波形因子",   "category": "时域"},
    "peak":            {"index": 10, "name": "峰值",       "category": "时域"},
    "min_val":         {"index": 11, "name": "最小值",     "category": "时域"},
    "peak_to_peak":    {"index": 12, "name": "峰峰值",     "category": "时域"},

    # ---- 频域特征 (13-18) ----
    "dominant_freq":     {"index": 13, "name": "主导频率",    "category": "频域"},
    "spectral_centroid": {"index": 14, "name": "频谱质心",    "category": "频域"},
    "spectral_bandwidth":{"index": 15, "name": "频谱带宽",    "category": "频域"},
    "low_energy_ratio":  {"index": 16, "name": "低频能量比",  "category": "频域"},
    "mid_energy_ratio":  {"index": 17, "name": "中频能量比",  "category": "频域"},
    "high_energy_ratio": {"index": 18, "name": "高频能量比",  "category": "频域"},
}

# 总特征数
N_FEATURES: int = len(FEATURE_REGISTRY)

# 默认启用的特征（全部）
DEFAULT_ENABLED_FEATURES: list[str] = list(FEATURE_REGISTRY.keys())


class FeatureExtractor:
    """信号特征提取器

    提取时域统计特征和频域特征，用于聚类/分类分析。

    支持通过 enabled_features 选择启用的特征子集：
        >>> fe = FeatureExtractor(enabled_features=["rms", "peak", "kurtosis"])
        >>> features = fe.extract_all(signal, fs=1000)
        >>> features.shape  # (n_windows, 3)
    """

    def __init__(
        self,
        window_size: int = 1024,
        overlap_ratio: float = 0.5,
        enabled_features: list[str] | None = None,
    ) -> None:
        """初始化特征提取器

        Args:
            window_size: 滑动窗口大小
            overlap_ratio: 窗口重叠比例 (0~1)
            enabled_features: 启用的特征 key 列表，None 表示全部启用
        """
        self._window_size: int = window_size
        self._overlap_ratio: float = overlap_ratio
        self.set_enabled_features(enabled_features)

    def slide_window(self, data: np.ndarray) -> np.ndarray:
        """滑动窗口切分信号

        将长信号按固定窗口大小和重叠率切成多段，用于后续特征提取或直接送入检测器。

        Args:
            data: 信号数据 (n_samples,)

        Returns:
            窗口矩阵 (n_windows, window_size)
        """
        step = max(1, int(self._window_size * (1 - self._overlap_ratio)))
        n = len(data)
        windows: list[np.ndarray] = []
        start = 0
        while start + self._window_size <= n:
            windows.append(data[start:start + self._window_size])
            start += step
        if not windows:
            windows.append(data)
        return np.array(windows)

    @staticmethod
    def extract_statistical(data: np.ndarray) -> np.ndarray:
        """提取时域统计特征

        Args:
            data: 信号数据 (n_samples,) 或 (n_windows, window_size)

        Returns:
            特征矩阵 (n_windows, n_features) 或 (1, n_features)
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)

        features_list: list[np.ndarray] = []

        for row in data:
            x = row[np.isfinite(row)]
            if len(x) == 0:
                features_list.append(np.zeros(13))
                continue

            mean_val = np.mean(x)
            var_val = np.var(x)
            std_val = np.std(x)
            rms_val = np.sqrt(np.mean(x ** 2))
            peak_val = np.max(np.abs(x))
            min_val = np.min(x)
            max_val = np.max(x)
            p2p_val = max_val - min_val  # 峰峰值 = max(x) - min(x)，非 max(|x|) - min(x)

            # 常量窗口的高阶矩没有统计意义，scipy 会返回 nan。
            if std_val <= 1e-12:
                kurtosis = 0.0
                skewness = 0.0
            else:
                kurtosis = float(scipy_stats.kurtosis(x))
                skewness = float(scipy_stats.skew(x))

            # 峰值因子
            crest_factor = peak_val / rms_val if rms_val > 1e-10 else 0.0

            # 脉冲因子
            impulse_factor = peak_val / (np.mean(np.abs(x)) + 1e-10)

            # 裕度因子: Peak / [mean(√|x|)]²  （标准定义，对冲击信号更敏感）
            sqrt_mean = np.mean(np.sqrt(np.abs(x)))
            margin_factor = peak_val / (sqrt_mean * sqrt_mean + 1e-10)

            # 波形因子
            shape_factor = rms_val / (np.mean(np.abs(x)) + 1e-10)

            row_features = np.array([
                mean_val, var_val, std_val, kurtosis, skewness,
                rms_val, crest_factor, impulse_factor, margin_factor,
                shape_factor, peak_val, min_val, p2p_val,
            ])
            features_list.append(np.nan_to_num(row_features, nan=0.0, posinf=0.0, neginf=0.0))

        return np.array(features_list)

    @staticmethod
    def extract_fft(data: np.ndarray, fs: float) -> np.ndarray:
        """提取频域特征

        Args:
            data: 信号数据 (n_samples,) 或 (n_windows, window_size)
            fs: 采样率 (Hz)

        Returns:
            频域特征矩阵 (n_windows, 6)
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)

        features_list: list[np.ndarray] = []

        for row in data:
            x = row[np.isfinite(row)]
            n = len(x)
            if n < 4:
                features_list.append(np.zeros(6))
                continue

            # FFT
            fft_vals = np.abs(np.fft.rfft(x))
            freqs = np.fft.rfftfreq(n, d=1.0 / fs)

            # 主导频率
            dom_idx = np.argmax(fft_vals)
            dominant_freq = freqs[dom_idx]

            # 频谱质心
            power_sum = np.sum(fft_vals)
            if power_sum > 0:
                spectral_centroid = np.sum(freqs * fft_vals) / power_sum
            else:
                spectral_centroid = 0.0

            # 频谱带宽
            if power_sum > 0:
                spectral_bandwidth = np.sqrt(
                    np.sum(((freqs - spectral_centroid) ** 2) * fft_vals) / power_sum
                )
            else:
                spectral_bandwidth = 0.0

            # 频带能量比
            nyquist = fs / 2
            low_band = freqs <= (nyquist / 3)
            mid_band = (freqs > nyquist / 3) & (freqs <= 2 * nyquist / 3)
            high_band = freqs > 2 * nyquist / 3

            total_energy = np.sum(fft_vals) + 1e-10
            low_energy_ratio = np.sum(fft_vals[low_band]) / total_energy
            mid_energy_ratio = np.sum(fft_vals[mid_band]) / total_energy
            high_energy_ratio = np.sum(fft_vals[high_band]) / total_energy

            features_list.append(np.array([
                dominant_freq, spectral_centroid, spectral_bandwidth,
                low_energy_ratio, mid_energy_ratio, high_energy_ratio,
            ]))

        return np.array(features_list)

    def extract_all(self, data: np.ndarray, fs: float = 1.0) -> np.ndarray:
        """提取所有特征（统计 + 频域），按 enabled_features 筛选列

        使用滑动窗口对长信号分段提取特征。

        Args:
            data: 信号数据 (n_samples,) 或 (n_windows, window_size)
            fs: 采样率 (Hz)

        Returns:
            特征矩阵 (n_windows, n_enabled_features)
        """
        if data.ndim == 1:
            data = self.slide_window(data)

        stat_features = self.extract_statistical(data)
        fft_features = self.extract_fft(data, fs)

        all_features = np.hstack([stat_features, fft_features])

        # 按启用的特征列筛选
        if self._enabled_indices is not None:
            return all_features[:, self._enabled_indices]
        return all_features

    # ---- 特征选择接口 ----

    @property
    def enabled_features(self) -> list[str]:
        """当前启用的特征 key 列表"""
        return list(self._enabled_features)

    def set_enabled_features(self, feature_keys: list[str] | None) -> None:
        """设置启用的特征

        Args:
            feature_keys: 特征 key 列表，None 或空列表表示全部启用
        """
        if not feature_keys:
            self._enabled_features = DEFAULT_ENABLED_FEATURES
            self._enabled_indices = None  # None = 全部
        else:
            # 只保留有效的 key
            valid = [k for k in feature_keys if k in FEATURE_REGISTRY]
            if not valid:
                logger.warning("没有有效的特征 key，回退到全部启用")
                self._enabled_features = DEFAULT_ENABLED_FEATURES
                self._enabled_indices = None
            else:
                self._enabled_features = valid
                self._enabled_indices = [
                    FEATURE_REGISTRY[k]["index"] for k in valid
                ]
                if len(valid) < N_FEATURES:
                    logger.info(
                        f"特征选择: {len(valid)}/{N_FEATURES} 个启用 → "
                        + ", ".join(FEATURE_REGISTRY[k]["name"] for k in valid)
                    )

    @classmethod
    def get_all_feature_keys(cls) -> list[str]:
        """获取所有特征 key 列表（按索引顺序）"""
        return sorted(FEATURE_REGISTRY, key=lambda k: FEATURE_REGISTRY[k]["index"])

    @classmethod
    def get_feature_metadata(cls, key: str) -> dict | None:
        """获取单个特征的元数据"""
        return FEATURE_REGISTRY.get(key)

    @classmethod
    def get_features_by_category(cls) -> dict[str, list[str]]:
        """按类别分组返回特征 key"""
        groups: dict[str, list[str]] = {}
        for key, meta in sorted(FEATURE_REGISTRY.items(), key=lambda x: x[1]["index"]):
            cat = meta["category"]
            groups.setdefault(cat, []).append(key)
        return groups

    @classmethod
    def get_feature_names(cls, enabled_features: list[str] | None = None) -> list[str]:
        """获取特征名称列表

        Args:
            enabled_features: 启用的特征 key 列表，None 表示全部

        Returns:
            特征名称列表（中文）
        """
        keys = enabled_features or DEFAULT_ENABLED_FEATURES
        return [FEATURE_REGISTRY[k]["name"] for k in keys if k in FEATURE_REGISTRY]

    @classmethod
    def compute_contribution(
        cls,
        features: np.ndarray,
        labels: np.ndarray | None = None,
        method: str = "variance",
        feature_keys: list[str] | None = None,
    ) -> list[dict]:
        """计算特征贡献度排名

        支持三种方法：
        - "variance": 方差贡献度（通用，无需标签）
        - "anova":   ANOVA F-value（需聚类标签，簇间方差/簇内方差）
        - "all":     综合两种方法，取平均排名

        Args:
            features: 特征矩阵 (n_samples, n_features)
            labels: 聚类/检测标签（-1=噪声），variance 方法可省略
            method: 计算方法
            feature_keys: 与 features 列顺序一致的特征 key。None 表示完整 19 维默认顺序。

        Returns:
            贡献度列表，按贡献度降序排列：
            [{key, name, score, rank}, ...]
        """
        n_features = features.shape[1]
        enabled = list(feature_keys) if feature_keys else cls.get_all_feature_keys()
        if len(enabled) != n_features:
            logger.warning(
                f"特征矩阵列数 ({n_features}) != 特征 key 数 ({len(enabled)})，"
                "将按可匹配列数截断"
            )
            if len(enabled) < n_features:
                enabled = enabled + [f"feature_{i + 1}" for i in range(len(enabled), n_features)]
            else:
                enabled = enabled[:n_features]

        scores: list[tuple[str, float]] = []

        if method in ("variance", "all"):
            # 方差贡献度：归一化后作为百分比
            variances = np.var(features, axis=0)
            var_sum = variances.sum()
            if var_sum > 1e-10:
                var_contrib = variances / var_sum
            else:
                var_contrib = np.ones(n_features) / n_features
            scores.extend(
                (enabled[i], float(var_contrib[i])) for i in range(n_features)
            )

        if method in ("anova", "all") and labels is not None:
            # ANOVA F-value：簇间方差 / 簇内方差
            from sklearn.feature_selection import f_classif
            valid = labels >= 0  # 排除噪声点 (-1)
            if valid.sum() >= 2 and len(set(labels[valid])) >= 2:
                try:
                    f_scores, _ = f_classif(features[valid], labels[valid])
                    f_sum = f_scores.sum()
                    if f_sum > 1e-10:
                        f_contrib = f_scores / f_sum
                    else:
                        f_contrib = np.ones(n_features) / n_features
                    scores.extend(
                        (enabled[i], float(f_contrib[i])) for i in range(n_features)
                    )
                except Exception:
                    logger.warning("ANOVA 计算失败，跳过", exc_info=True)
            else:
                logger.debug("有效聚类数不足，跳过 ANOVA 贡献度计算")

        # 如果使用了 "all" 方法，按 key 聚合取平均
        if method == "all" and len(scores) == 2 * n_features:
            from collections import defaultdict
            aggregated: dict[str, list[float]] = defaultdict(list)
            for key, score in scores:
                aggregated[key].append(score)
            scores = [
                (key, np.mean(vals)) for key, vals in aggregated.items()
            ]

        # 按贡献度降序排列
        scores.sort(key=lambda x: x[1], reverse=True)

        result: list[dict] = []
        for rank, (key, score) in enumerate(scores, start=1):
            meta = cls.get_feature_metadata(key)
            name = meta["name"] if meta else key
            result.append({
                "key": key,
                "name": name,
                "score": round(float(score), 4),
                "rank": rank,
            })

        return result
