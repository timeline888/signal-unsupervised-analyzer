# 信号无监督分析工具 — 特征指标技术说明书

> **版本**：v1.0 | **日期**：2026-05-28 | **特征总数**：19 个（13 时域 + 6 频域）

---

## 目录

1. [概述](#1-概述)
2. [预处理：滑动窗口机制](#2-预处理滑动窗口机制)
3. [时域统计特征（13 个）](#3-时域统计特征13-个)
4. [频域特征（6 个）](#4-频域特征6-个)
5. [特征贡献度排名](#5-特征贡献度排名)
6. [特征选择接口](#6-特征选择接口)
7. [无监督异常检测算法（5 种）](#7-无监督异常检测算法)
8. [聚类分析算法（3 种）](#8-聚类分析算法)
9. [附录](#附录-a特征索引速查表)

---

## 1. 概述

本系统从振动信号（如轴承、齿轮箱）中提取 **13 个时域统计特征** 和 **6 个频域特征**，构成 19 维特征向量，用于后续的无监督异常检测（Isolation Forest / One-Class SVM / AutoEncoder / LOF / Elliptic Envelope）和聚类分析（KMeans / DBSCAN / GMM）。

### 特征分类

| 类别 | 数量 | 特征列表 |
|------|------|----------|
| **有量纲时域特征** | 7 | 均值、方差、标准差、RMS、峰值、最小值、峰峰值 |
| **无量纲时域特征** | 6 | 峰度、偏度、峰值因子、脉冲因子、裕度因子、波形因子 |
| **频域特征** | 6 | 主导频率、频谱质心、频谱带宽、低/中/高频能量比 |

> **有量纲 vs. 无量纲**：有量纲特征依赖信号幅值（如 RMS 随负载变化），无量纲特征对工况变化不敏感，更适合跨工况故障诊断。

---

## 2. 预处理：滑动窗口机制

### 原理

长时振动信号不能直接送入模型。系统采用**固定长度滑动窗口**对信号分段，在每个窗口内计算 19 个特征。

```
原始信号: [====================================================]  (N 点)
                  │← window_size →│
                               │← step →│
                                        │← window_size →│
窗口1:          [================]
窗口2:                    [================]
窗口3:                             [================]
...
```

### 数学公式

- **窗口数**：$$M = \left\lfloor \frac{N - W}{\text{step}} \right\rfloor + 1$$，其中 $W$ = `window_size`，$N$ = 信号长度
- **滑动步长**：$$\text{step} = \max\left(1,\; W \times (1 - r)\right)$$，其中 $r$ = `overlap_ratio`
- **重叠点数**：$W - \text{step} = W \times r$

### Python 核心代码

```python
def extract_all(self, data: np.ndarray, fs: float = 1.0) -> np.ndarray:
    if data.ndim == 1:
        step = max(1, int(self._window_size * (1 - self._overlap_ratio)))
        n = len(data)
        windows: list[np.ndarray] = []
        start = 0
        while start + self._window_size <= n:
            windows.append(data[start:start + self._window_size])
            start += step
        if not windows:
            windows.append(data)
        data = np.array(windows)

    stat_features = self.extract_statistical(data)
    fft_features = self.extract_fft(data, fs)
    all_features = np.hstack([stat_features, fft_features])

    if self._enabled_indices is not None:
        return all_features[:, self._enabled_indices]
    return all_features
```

### 参数特点

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `window_size` | 1024 | 越大频率分辨率越高，但窗口数越少 |
| `overlap_ratio` | 0.5 | 50% 重叠，平衡时间分辨率和计算效率 |

---

## 3. 时域统计特征（13 个）

给定窗口内信号序列 $$x = \{x_1, x_2, \ldots, x_W\}$$，其中 $W$ 为窗口大小。

### 3.1 均值（Mean）

**key**: `mean` | **category**: 时域 | **type**: 有量纲

**数学公式**：
$$\bar{x} = \frac{1}{W}\sum_{i=1}^{W} x_i$$

**Python 代码**：
```python
mean_val = np.mean(x)
```

**特点**：
- 反映信号直流偏置
- 对零均值信号恒为 0，故障诊断中通常不单独使用
- 变化缓慢，适合检测传感器漂移

---

### 3.2 方差（Variance）

**key**: `variance` | **category**: 时域 | **type**: 有量纲

**数学公式**：
$$\sigma^2 = \frac{1}{W}\sum_{i=1}^{W}(x_i - \bar{x})^2$$

**Python 代码**：
```python
var_val = np.var(x)
```

**特点**：
- 度量信号能量分散程度
- 故障发生时振动幅值波动增大，方差上升
- 对能量变化敏感

---

### 3.3 标准差（Standard Deviation）

**key**: `std` | **category**: 时域 | **type**: 有量纲

**数学公式**：
$$\sigma = \sqrt{\frac{1}{W}\sum_{i=1}^{W}(x_i - \bar{x})^2}$$

**Python 代码**：
```python
std_val = np.std(x)
```

**特点**：
- 与信号同量纲，物理意义直观
- 标准差增大 → 振动强度增大 → 可能预示轴承磨损、不平衡等故障
- 对负载变化敏感

---

### 3.4 峰度（Kurtosis）

**key**: `kurtosis` | **category**: 时域 | **type**: 无量纲

**数学公式**（Fisher 定义，减去 3）：
$$K = \frac{\frac{1}{W}\sum_{i=1}^{W}(x_i - \bar{x})^4}{\sigma^4} - 3$$

**Python 代码**：
```python
from scipy import stats as scipy_stats
kurtosis = float(scipy_stats.kurtosis(x))
```

**特点**：
- ⭐ **冲击信号最敏感指标之一**
- 正常轴承信号 $K \approx 0$（近似正态分布）
- 早期故障产生冲击脉冲 → $K > 3$（尾部分布厚）
- 严重故障时冲击密集 → $K \approx 0$（趋于正态），存在**回落陷阱**
- 无量纲，对转速和负载不敏感

---

### 3.5 偏度（Skewness）

**key**: `skewness` | **category**: 时域 | **type**: 无量纲

**数学公式**：
$$S = \frac{\frac{1}{W}\sum_{i=1}^{W}(x_i - \bar{x})^3}{\sigma^3}$$

**Python 代码**：
```python
skewness = float(scipy_stats.skew(x))
```

**特点**：
- 反映信号分布的不对称性
- $S = 0$：对称分布（正常）
- $S > 0$：正偏（更多正峰，如单侧冲击）
- $S < 0$：负偏（更多负谷，如碰摩）
- 无量纲，工况鲁棒

---

### 3.6 RMS（均方根值 / 有效值）

**key**: `rms` | **category**: 时域 | **type**: 有量纲

**数学公式**：
$$RMS = \sqrt{\frac{1}{W}\sum_{i=1}^{W} x_i^2}$$

**Python 代码**：
```python
rms_val = np.sqrt(np.mean(x ** 2))
```

**特点**：
- ⭐ **振动能量最直接度量**
- 与振动烈度标准（ISO 10816）直接关联
- 趋势单调递增：正常 < 早期故障 < 严重故障
- 适合做趋势分析和阈值报警
- 缺点：对负载变化敏感，无法区分故障类型

---

### 3.7 峰值因子（Crest Factor）

**key**: `crest_factor` | **category**: 时域 | **type**: 无量纲

**数学公式**：
$$C_f = \frac{\max|x_i|}{RMS}$$

**Python 代码**：
```python
peak_val = np.max(np.abs(x))
crest_factor = peak_val / rms_val if rms_val > 1e-10 else 0.0
```

**特点**：
- ⭐ **衡量冲击程度**
- 正常信号：$C_f \approx 2 \sim 5$（接近正弦波）
- 有冲击：$C_f \gg 5$
- 无量纲，对载荷和转速不敏感
- 早期故障时上升，晚期故障（振动整体增大）时可能回落

---

### 3.8 脉冲因子（Impulse Factor）

**key**: `impulse_factor` | **category**: 时域 | **type**: 无量纲

**数学公式**：
$$I_f = \frac{\max|x_i|}{\frac{1}{W}\sum_{i=1}^{W}|x_i|}$$

**Python 代码**：
```python
impulse_factor = peak_val / (np.mean(np.abs(x)) + 1e-10)
```

**特点**：
- 度量峰值相对于平均绝对值的倍率
- 对冲击脉冲极其敏感
- 无量纲，工况鲁棒
- 早期故障时明显增大

---

### 3.9 裕度因子（Margin Factor / Clearance Factor）

**key**: `margin_factor` | **category**: 时域 | **type**: 无量纲

**数学公式**（标准定义，使用 $\sqrt{|x|}$ 增强对冲击的灵敏度）：
$$L = \frac{\max|x_i|}{\left(\frac{1}{W}\sum_{i=1}^{W}\sqrt{|x_i|}\right)^2}$$

**Python 代码**：
```python
sqrt_mean = np.mean(np.sqrt(np.abs(x)))
margin_factor = peak_val / (sqrt_mean * sqrt_mean + 1e-10)
```

**特点**：
- ⭐ **故障敏感度极高**，常用于早期故障预警
- 分子取平方根后再取均值 → 对微小冲击有放大效应
- 正常值较小，故障时急剧增大
- 无量纲，工况鲁棒

---

### 3.10 波形因子（Shape Factor）

**key**: `shape_factor` | **category**: 时域 | **type**: 无量纲

**数学公式**：
$$S_f = \frac{RMS}{\frac{1}{W}\sum_{i=1}^{W}|x_i|}$$

**Python 代码**：
```python
shape_factor = rms_val / (np.mean(np.abs(x)) + 1e-10)
```

**特点**：
- 正弦波：$S_f \approx 1.11$
- 冲击信号：$S_f$ 增大
- 白噪声：$S_f \approx 1.25$
- 变化范围小，通常配合其他特征使用

---

### 3.11 峰值（Peak）

**key**: `peak` | **category**: 时域 | **type**: 有量纲

**数学公式**：
$$\text{Peak} = \max|x_i|$$

**Python 代码**：
```python
peak_val = np.max(np.abs(x))
```

**特点**：
- 信号最大瞬时幅值
- 直接反映冲击强度
- 对噪声和偶然干扰敏感

---

### 3.12 最小值（Minimum）

**key**: `min_val` | **category**: 时域 | **type**: 有量纲

**数学公式**：
$$\text{Min} = \min_i x_i$$

**Python 代码**：
```python
min_val = np.min(x)
```

**特点**：
- 反映负向偏移的极值
- 与峰值配合可判断是否对称
- 碰摩故障时最小值显著下降

---

### 3.13 峰峰值（Peak-to-Peak）

**key**: `peak_to_peak` | **category**: 时域 | **type**: 有量纲

**数学公式**：
$$\text{PkPk} = \max_i x_i - \min_i x_i$$

**Python 代码**：
```python
max_val = np.max(x)
min_val = np.min(x)
p2p_val = max_val - min_val
```

**特点**：
- 信号摆幅的直接度量
- 与间隙、松动等机械故障高度相关
- 轴不对中时峰峰值增大

---

## 4. 频域特征（6 个）

对每窗口信号 $x$ 做实 FFT，得到频谱幅度 $|X(f_k)|$ 和对应频率 $f_k$：

$$|X(f_k)| = \left|\sum_{n=0}^{N-1} x_n \cdot e^{-j2\pi kn/N}\right|,\quad k=0,1,\ldots,\lfloor N/2\rfloor$$

### 4.1 主导频率（Dominant Frequency）

**key**: `dominant_freq` | **category**: 频域

**数学公式**：
$$f_{\text{dom}} = f_{\arg\max_k |X(f_k)|}$$

**Python 代码**：
```python
fft_vals = np.abs(np.fft.rfft(x))
freqs = np.fft.rfftfreq(n, d=1.0 / fs)
dom_idx = np.argmax(fft_vals)
dominant_freq = freqs[dom_idx]
```

**特点**：
- 频谱中幅值最大的频率分量
- 对应转频、啮合频率或共振频率
- 故障时主导频率可能迁移 → 反映故障特征频率的出现

---

### 4.2 频谱质心（Spectral Centroid）

**key**: `spectral_centroid` | **category**: 频域

**数学公式**：
$$f_c = \frac{\sum_{k} f_k \cdot |X(f_k)|}{\sum_{k} |X(f_k)|}$$

**Python 代码**：
```python
power_sum = np.sum(fft_vals)
spectral_centroid = np.sum(freqs * fft_vals) / power_sum if power_sum > 0 else 0.0
```

**特点**：
- 频谱的"重心"频率 → 能量集中在哪个频段
- 低频故障（不平衡）→ 质心偏低
- 高频故障（轴承）→ 质心偏高
- 对频谱整体偏移敏感

---

### 4.3 频谱带宽（Spectral Bandwidth）

**key**: `spectral_bandwidth` | **category**: 频域

**数学公式**：
$$B = \sqrt{\frac{\sum_{k}(f_k - f_c)^2 \cdot |X(f_k)|}{\sum_{k}|X(f_k)|}}$$

**Python 代码**：
```python
spectral_bandwidth = np.sqrt(
    np.sum(((freqs - spectral_centroid) ** 2) * fft_vals) / power_sum
) if power_sum > 0 else 0.0
```

**特点**：
- 频谱能量围绕质心的扩散程度
- 带宽增大 → 频带展宽 → 可能存在调制或冲击
- 轴承故障时，共振区能量扩散 → 带宽增大
- 正常窄带信号 → 带宽较小

---

### 4.4–4.6 频带能量比（Energy Ratios）

**keys**: `low_energy_ratio`, `mid_energy_ratio`, `high_energy_ratio` | **category**: 频域

**频带划分**（等分 Nyquist 频率 $f_s/2$）：
$$\text{Low: } [0, f_s/6];\quad \text{Mid: } (f_s/6, f_s/3];\quad \text{High: } (f_s/3, f_s/2]$$

**数学公式**：
$$E_{\text{band}} = \frac{\sum_{f_k \in \text{band}} |X(f_k)|}{\sum_{\text{all } k} |X(f_k)|}$$

**Python 代码**：
```python
nyquist = fs / 2
low_band  = freqs <= (nyquist / 3)
mid_band  = (freqs > nyquist / 3) & (freqs <= 2 * nyquist / 3)
high_band = freqs > 2 * nyquist / 3

total_energy = np.sum(fft_vals) + 1e-10
low_energy_ratio  = np.sum(fft_vals[low_band])  / total_energy
mid_energy_ratio  = np.sum(fft_vals[mid_band])  / total_energy
high_energy_ratio = np.sum(fft_vals[high_band]) / total_energy
```

**特点**：

| 特征 | 含义 | 故障表现 |
|------|------|----------|
| 低频能量比 | 转频及低次谐波能量占比 | 不平衡、不对中→增大 |
| 中频能量比 | 中频段能量占比 | 齿轮啮合→增大 |
| 高频能量比 | 高频段（共振区）能量占比 | 轴承早期故障→增大 |

- 三者之和恒为 1，形成互补关系
- 可以定位故障大致频段
- 对工况变化具有一定的鲁棒性

---

## 5. 特征贡献度排名

### 概述

系统提供**特征贡献度排名**功能，帮助用户识别哪些特征对聚类结果贡献最大。

### 计算方法

| 方法 | 原理 | 公式 | 依赖 |
|------|------|------|------|
| **方差贡献度** | 各特征方差占方差总和的比例 | $\text{score}_j = \frac{\sigma_j^2}{\sum_k \sigma_k^2}$ | 无 |
| **ANOVA F-value** | 簇间方差平方和 / 簇内方差平方和 | $F_j = \frac{\text{SS}_{\text{between},j}}{\text{SS}_{\text{within},j}}$ | 需聚类标签 |
| **综合 (all)** | 方差 + ANOVA 取平均 | $\text{score}_j = \frac{\text{var}_j + F_j/\sum F}{2}$ | 需聚类标签 |

### 核心代码

```python
@classmethod
def compute_contribution(cls, features, labels=None, method="variance"):
    # 方差贡献度
    variances = np.var(features, axis=0)
    var_contrib = variances / variances.sum()

    # ANOVA F-value（如有标签）
    if labels is not None:
        from sklearn.feature_selection import f_classif
        valid = labels >= 0
        f_scores, _ = f_classif(features[valid], labels[valid])
        f_contrib = f_scores / f_scores.sum()

    # 降序排列
    scores.sort(key=lambda x: x[1], reverse=True)
    return [{"key": k, "name": n, "score": s, "rank": r}
            for r, (k, s) in enumerate(scores, 1)]
```

---

## 6. 特征选择接口

### 概述

用户可通过特征选择对话框自由启用/禁用任意特征。选择结果持久化到 `config/defaults.yaml`。

### 接口

| 方法 | 说明 |
|------|------|
| `FeatureExtractor(enabled_features=["rms", "kurtosis"])` | 初始化时指定启用的特征 |
| `fe.set_enabled_features(keys)` | 运行时动态切换 |
| `fe.enabled_features` | 查看当前启用的特征列表 |
| `FeatureExtractor.get_all_feature_keys()` | 获取所有特征 key |
| `FeatureExtractor.get_feature_names(keys)` | 获取特征中文名 |
| `FeatureExtractor.get_features_by_category()` | 按时域/频域分组 |

### 配置示例（`config/defaults.yaml`）

```yaml
preprocessing:
  window_size: 1024
  overlap_ratio: 0.5
  enabled_features: []  # 空 = 全部；或指定列表，如 [rms, kurtosis, dominant_freq]
```

---

## 附录 A：特征索引速查表

| # | key | 中文名 | 类别 | 类型 | 故障敏感度 |
|---|-----|--------|------|------|-----------|
| 1 | `mean` | 均值 | 时域 | 有量纲 | ★☆☆ |
| 2 | `variance` | 方差 | 时域 | 有量纲 | ★★☆ |
| 3 | `std` | 标准差 | 时域 | 有量纲 | ★★☆ |
| 4 | `kurtosis` | 峰度 | 时域 | 无量纲 | ★★★ |
| 5 | `skewness` | 偏度 | 时域 | 无量纲 | ★★☆ |
| 6 | `rms` | RMS | 时域 | 有量纲 | ★★★ |
| 7 | `crest_factor` | 峰值因子 | 时域 | 无量纲 | ★★★ |
| 8 | `impulse_factor` | 脉冲因子 | 时域 | 无量纲 | ★★★ |
| 9 | `margin_factor` | 裕度因子 | 时域 | 无量纲 | ★★★ |
| 10 | `shape_factor` | 波形因子 | 时域 | 无量纲 | ★☆☆ |
| 11 | `peak` | 峰值 | 时域 | 有量纲 | ★★☆ |
| 12 | `min_val` | 最小值 | 时域 | 有量纲 | ★☆☆ |
| 13 | `peak_to_peak` | 峰峰值 | 时域 | 有量纲 | ★★☆ |
| 14 | `dominant_freq` | 主导频率 | 频域 | — | ★★☆ |
| 15 | `spectral_centroid` | 频谱质心 | 频域 | — | ★★☆ |
| 16 | `spectral_bandwidth` | 频谱带宽 | 频域 | — | ★★☆ |
| 17 | `low_energy_ratio` | 低频能量比 | 频域 | — | ★★☆ |
| 18 | `mid_energy_ratio` | 中频能量比 | 频域 | — | ★★☆ |
| 19 | `high_energy_ratio` | 高频能量比 | 频域 | — | ★★★ |

## 附录 B：无量纲特征在故障诊断中的典型变化趋势

| 特征 | 正常→早期故障 | 早期→严重故障 | 注意事项 |
|------|:-----------:|:-----------:|----------|
| 峰度 | ↑↑ | ↓ | 回落陷阱 |
| 偏度 | ↑/− | ↑ | 取决于故障模式 |
| 峰值因子 | ↑↑ | ↓ | 回落陷阱 |
| 脉冲因子 | ↑↑ | ↑/− | 持续敏感 |
| 裕度因子 | ↑↑↑ | ↑↑ | 最敏感 |
| 波形因子 | ↓ | ↓ | 变化幅度小 |

> **回落陷阱**：早期冲击使无量纲指标急剧升高；严重故障时振动整体增大导致分母变大，指标反而回落至正常水平。应结合有量纲指标（RMS、峰峰值）综合判断。

---

## 7. 无监督异常检测算法

本系统集成 **5 种**异常检测算法，按核心思想分为三类：

| 类别 | 算法 | 核心思想 |
|------|------|----------|
| 基于树 | **Isolation Forest** | 随机分割隔离异常点 |
| 基于边界 | **One-Class SVM**、**Elliptic Envelope** | 学习正常数据边界 |
| 基于密度/重构 | **LOF**、**AutoEncoder** | 密度差异 / 重构误差 |

---

### 7.1 孤立森林 (Isolation Forest)

**原理**

核心直觉：异常点是"少而不同"的——它们远离正常样本，只需很少的随机分割就能被隔离。算法构建多棵随机二叉树，用样本在树中的**平均路径长度**作为异常分数。路径越短 = 越容易被隔离 = 越异常。

**数学公式**

给定 $n$ 个样本，第 $i$ 个样本在所有树中的平均路径长度 $h(x_i)$，异常分数定义为：

$$s(x_i, n) = 2^{-\frac{h(x_i)}{c(n)}}$$

其中 $c(n)$ 是 $n$ 个样本在二叉搜索树中的平均路径长度（用于归一化）：

$$c(n) = 2H(n-1) - \frac{2(n-1)}{n}$$

$H(k)$ 为调和数 $H(k) = \ln k + \gamma$（$\gamma \approx 0.5772$ 欧拉常数）。

- $s \approx 1$ → 异常（路径很短）
- $s \approx 0.5$ → 无法判断
- $s \ll 0.5$ → 正常

**Python 核心代码**

```python
from sklearn.ensemble import IsolationForest

class IsolationForestDetector(BaseDetector):
    def fit(self, data: np.ndarray):
        data = ensure_2d(data)
        self._model = IsolationForest(**self._params)
        self._model.fit(data)
        return self

    def predict(self, data: np.ndarray) -> np.ndarray:
        # sklearn 输出: 1=正常, -1=异常 → 转换为: 0=正常, 1=异常
        raw_labels = self._model.predict(ensure_2d(data))
        self._labels_ = (raw_labels == -1).astype(int)
        self._scores_ = invert_and_normalize_scores(
            self._model.decision_function(data), self._labels_
        )
        return self._labels_
```

**特点**

- ✅ 线性时间复杂度 $O(n \log n)$，适合大规模数据
- ✅ 对高维数据友好，"维度灾难"影响小
- ✅ 无需距离度量，无需归一化
- ✅ 可设置 `contamination` 控制异常比例
- ⚠️ 结果有随机性，需设置 `random_state` 保证可重复
- ⚠️ 对全局异常敏感，对局部异常（密度差异）不如 LOF

---

### 7.2 单类支持向量机 (One-Class SVM)

**原理**

将数据映射到高维特征空间（核技巧），寻找一个**超平面**将正常数据与原点最大程度分离。决策边界是"包围"正常数据的紧致边界。落在边界外的样本被标记为异常。

**数学公式**

对偶优化问题（$\nu$-SVM 形式）：

$$\min_{w,\rho,\xi} \frac{1}{2}\|w\|^2 + \frac{1}{\nu n}\sum_i \xi_i - \rho$$

约束：$w \cdot \Phi(x_i) \geq \rho - \xi_i,\; \xi_i \geq 0$

其中 $\Phi$ 是核函数映射，$\nu \in (0, 1]$ 控制异常比例上界。

决策函数（RBF 核 $K(x,y) = \exp(-\gamma\|x-y\|^2)$）：

$$f(x) = \sum_i \alpha_i K(x_i, x) - \rho$$

- $f(x) \geq 0$ → 正常（在边界内）
- $f(x) < 0$ → 异常（在边界外）

**Python 核心代码**

```python
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

class OneClassSVMDetector(BaseDetector):
    def fit(self, data: np.ndarray):
        data = ensure_2d(data)
        # RBF 核对尺度敏感，自动归一化
        if self._params.get("kernel") == "rbf":
            self._scaler = StandardScaler()
            data = self._scaler.fit_transform(data)
        self._model = OneClassSVM(**self._params)
        self._model.fit(data)
        return self

    def predict(self, data: np.ndarray) -> np.ndarray:
        data = ensure_2d(data)
        if self._scaler is not None:
            data = self._scaler.transform(data)
        raw_labels = self._model.predict(data)
        self._labels_ = (raw_labels == -1).astype(int)  # -1→异常
        return self._labels_
```

**特点**

- ✅ 核技巧处理非线性边界，RBF 核最常用
- ✅ 通过 $\nu$ 参数控制异常比例
- ✅ 对训练样本数不敏感（只依赖支持向量）
- ⚠️ RBF 核下 $O(n^2)$ 复杂度，不适合超大规模
- ⚠️ 核参数 $\gamma$ 和 $\nu$ 需要调优
- ⚠️ 对特征尺度敏感（已通过自动 StandardScaler 解决）

---

### 7.3 自动编码器 (AutoEncoder)

**原理**

训练一个神经网络将输入**压缩到低维隐空间再重建**。正常数据能被准确重建（误差小），异常数据因为特征模式不同，重建误差显著增大。基于重建误差设定阈值来判定异常。

**架构**

```
输入层 → [编码器: 压缩] → 瓶颈层 → [解码器: 重建] → 输出层
 n_dim     64→32→16       16维      16→32→64        n_dim
```

结构对称：编码器和解码器互逆。

**数学公式**

- 编码：$h = \sigma_e(W_e x + b_e)$
- 解码：$\hat{x} = \sigma_d(W_d h + b_d)$
- 重建误差（MSE）：$\mathcal{L} = \frac{1}{n}\sum_i \|x_i - \hat{x}_i\|^2$
- 异常判定：$\text{anomaly if } \|x - \hat{x}\|^2 > \text{threshold}$
- 阈值：训练集重建误差的第 $p$ 百分位数（默认 $p=95$）

**Python 核心代码**

```python
import torch
import torch.nn as nn

class AutoEncoder(nn.Module):
    """对称自编码器: [n, h1, h2, h3, ..., h2, h1, n]"""
    def __init__(self, input_dim: int, hidden_layers: list[int]):
        super().__init__()
        # 编码器
        encoder = []
        prev = input_dim
        for h in hidden_layers:
            encoder.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        self._encoder = nn.Sequential(*encoder)
        # 解码器（对称翻转）
        decoder = []
        for h in reversed(hidden_layers) + [input_dim]:
            decoder.append(nn.Linear(prev, h))
            if h != input_dim:
                decoder.append(nn.ReLU())
            prev = h
        self._decoder = nn.Sequential(*decoder)

    def forward(self, x):
        return self._decoder(self._encoder(x))

class AutoEncoderDetector(BaseDetector):
    def fit(self, data: np.ndarray):
        # 构建模型 + Adam 优化器训练
        model = AutoEncoder(n_features, [64, 32, 16]).to(device)
        for epoch in range(epochs):
            for batch in train_loader:
                loss = criterion(model(batch), batch)
                loss.backward()
                optimizer.step()
        # 验证集上取重建误差95分位数为阈值
        errors = torch.mean((model(val) - val) ** 2, dim=1)
        self._threshold = np.percentile(errors, 95)

    def predict(self, data: np.ndarray) -> np.ndarray:
        errors = torch.mean((model(x) - x) ** 2, dim=1)
        self._labels_ = (errors > self._threshold).astype(int)
        return self._labels_
```

**特点**

- ✅ 端到端学习，能自动发现复杂非线性异常模式
- ✅ 通过层数和宽度控制模型容量
- ✅ 对高维数据效果好（降维到瓶颈层）
- ⚠️ 训练需要 GPU 加速
- ⚠️ 样本数过少时容易过拟合
- ⚠️ 超参数多（层数、epochs、学习率、阈值分位数）

---

### 7.4 局部异常因子 (LOF — Local Outlier Factor)

**原理**

不比较全局密度，而是比较每个样本与其 $k$ 近邻的**局部密度**。如果某样本的局部密度显著低于邻居，则判定为异常。这能检测出"藏在密集区域边缘的异常"——全局角度看正常，但局部角度看异常。

**数学公式**

1. $k$-距离 $d_k(p)$：点 $p$ 到其第 $k$ 近邻的距离
2. 可达距离：$r(p, o) = \max(d_k(o), d(p, o))$
3. 局部可达密度：

   $$\text{lrd}(p) = \frac{|N_k(p)|}{\sum_{o \in N_k(p)} r(p, o)}$$

4. 局部异常因子：

   $$\text{LOF}(p) = \frac{\frac{1}{|N_k(p)|}\sum_{o \in N_k(p)} \text{lrd}(o)}{\text{lrd}(p)}$$

- $\text{LOF} \approx 1$ → 正常（密度与邻居相当）
- $\text{LOF} \gg 1$ → 异常（密度远低于邻居）

**Python 核心代码**

```python
from sklearn.neighbors import LocalOutlierFactor

class LOFDetector(BaseDetector):
    def fit(self, data: np.ndarray):
        data = ensure_2d(data)
        self._model = LocalOutlierFactor(
            n_neighbors=self._params["n_neighbors"],
            contamination=self._params["contamination"],
            novelty=False,
        )
        self._labels_ = self._model.fit_predict(data)
        self._labels_ = (self._labels_ == -1).astype(int)  # -1→异常
        return self
```

**特点**

- ✅ 能检测局部异常（不同密度区域的异常），与 Isolation Forest 互补
- ✅ 无参数假设，纯数据驱动
- ⚠️ 计算复杂度 $O(n^2 \log n)$，不适合大规模数据
- ⚠️ 高维数据下"距离"失去意义（维度灾难）
- ⚠️ $k$ 值需要根据数据规模合理设定

---

### 7.5 椭圆包络 (Elliptic Envelope)

**原理**

假设正常数据服从**多元高斯分布**，用**鲁棒协方差估计（MCD, Minimum Covariance Determinant）**拟合一个椭圆包络。MCD 通过寻找"最紧密"的 $h$ 个样本子集来估计均值和协方差，对异常值鲁棒。样本到椭圆中心的**Mahalanobis 距离**衡量异常程度。

**数学公式**

Mahalanobis 距离：

$$d_M(x) = \sqrt{(x - \mu)^T \Sigma^{-1} (x - \mu)}$$

其中 $\mu$ 和 $\Sigma$ 是 MCD 估计的鲁棒均值和协方差矩阵。

$d_M^2(x)$ 服从自由度为 $p$（特征数）的 $\chi^2$ 分布，阈值取 $\chi^2_{p, 1-\alpha}$：

$$\text{anomaly if } d_M^2(x) > \chi^2_{p, 1-\alpha}$$

**Python 核心代码**

```python
from sklearn.covariance import EllipticEnvelope

class EllipticEnvelopeDetector(BaseDetector):
    def fit(self, data: np.ndarray):
        data = ensure_2d(data)
        self._model = EllipticEnvelope(
            contamination=self._params["contamination"],
            support_fraction=self._params.get("support_fraction"),
        )
        self._labels_ = self._model.fit_predict(data)
        self._labels_ = (self._labels_ == -1).astype(int)  # -1→异常
        # Mahalanobis 距离作为异常分数
        self._scores_ = invert_and_normalize_scores(
            self._model.decision_function(data), self._labels_
        )
        return self
```

**特点**

- ✅ 考虑特征间相关性（椭圆可以倾斜）
- ✅ 高斯数据下最优（统计最优性）
- ✅ MCD 鲁棒估计，不受少量异常值影响
- ⚠️ **强假设**：数据必须是近似多元高斯分布
- ⚠️ 特征数 > 样本数时协方差矩阵奇异
- ⚠️ 计算复杂度 $O(n^3)$（MCD 迭代），适合中小规模

---

## 8. 聚类分析算法

本系统集成 **3 种**聚类算法：

| 算法 | 簇形状 | 软/硬聚类 | 需预设簇数 | 噪声处理 |
|------|--------|-----------|-----------|----------|
| KMeans | 球形 | 硬 | ✅ | ❌ |
| DBSCAN | 任意形状 | 硬 | ❌ | ✅ |
| GMM | 椭圆 | 软（概率） | ✅ | ❌ |

---

### 8.1 K-Means 聚类

**原理**

将 $n$ 个样本划分到 $K$ 个簇，**最小化簇内平方和**（WSS, Within-cluster Sum of Squares）。通过迭代的两步完成：(1) 分配 — 每个样本归入最近的质心；(2) 更新 — 重新计算每个簇的质心。收敛到局部最优。

**数学公式**

目标函数：

$$\min_{C_1,\ldots,C_K} \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|^2$$

其中 $\mu_k = \frac{1}{|C_k|}\sum_{x_i \in C_k} x_i$ 是簇 $C_k$ 的质心。

迭代步骤：
1. 分配：$C_k^{(t)} = \{x_i : \|x_i - \mu_k^{(t)}\| \leq \|x_i - \mu_j^{(t)}\| \;\forall j\}$
2. 更新：$\mu_k^{(t+1)} = \frac{1}{|C_k^{(t)}|}\sum_{x_i \in C_k^{(t)}} x_i$

**Python 核心代码**

```python
from sklearn.cluster import KMeans

class KMeansClusterer(BaseClusterer):
    def fit(self, data: np.ndarray):
        data = ensure_2d(data)
        n_clusters = self._params["n_clusters"]
        if len(data) < n_clusters:
            n_clusters = max(1, len(data))
        fit_params = dict(self._params)
        fit_params["n_clusters"] = n_clusters
        self._model = KMeans(**fit_params)
        self._model.fit(data)
        self._labels_ = self._model.labels_
        return self
```

**特点**

- ✅ 简单快速，$O(nKdi)$，适合大规模数据
- ✅ 收敛保证（目标函数单调下降）
- ❌ 需预设 $K$ 值（可用肘部法则辅助选择）
- ❌ 假设簇是球形且大小相似
- ❌ 对初始值敏感，需多次随机初始化（`n_init`）
- ❌ 无法处理噪声点，将每个样本强行归入某簇

---

### 8.2 DBSCAN 聚类

**原理**

基于**密度连通性**：在 $\varepsilon$ 邻域内有至少 `min_samples` 个样本的点称为**核心点**。从核心点出发，密度可达的样本属于同一簇。不满足核心点条件且不被任何核心点覆盖的为**噪声点**。

**数学定义**

给定 $\varepsilon$ 和 `min_samples`：

- **核心点**：$|N_\varepsilon(p)| \geq \text{min\_samples}$，其中 $N_\varepsilon(p) = \{q : \|p - q\| \leq \varepsilon\}$
- **直接密度可达**：$q$ 从核心点 $p$ 直接密度可达，若 $q \in N_\varepsilon(p)$
- **密度可达**：传递闭包
- **密度连通**：存在点 $o$ 使得 $p$ 和 $q$ 都从 $o$ 密度可达
- **簇**：密度连通的最大集合

**Python 核心代码**

```python
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

class DBSCANClusterer(BaseClusterer):
    def fit(self, data: np.ndarray):
        data = ensure_2d(data)
        # 数据范围大时自动归一化（eps 对尺度敏感）
        if np.ptp(data) > 10.0:
            data = StandardScaler().fit_transform(data)
        self._model = DBSCAN(**self._params)
        self._labels_ = self._model.fit_predict(data)  # -1=噪声
        return self
```

**特点**

- ✅ **不需要预设簇数**
- ✅ 可发现任意形状的簇（非球形）
- ✅ 自动识别噪声点（label=-1）
- ⚠️ $\varepsilon$ 参数对数据尺度极其敏感（已自动归一化）
- ⚠️ 密度差异大时效果差（可用 OPTICS 替代）
- ⚠️ 高维数据下效果下降

---

### 8.3 高斯混合模型 (GMM)

**原理**

假设数据由 $K$ 个多元高斯分布**混合**生成，通过 EM（Expectation-Maximization）算法估计每个高斯分量的均值 $\mu_k$、协方差 $\Sigma_k$ 和混合权重 $\pi_k$。与 KMeans 的硬分配不同，GMM 输出每个样本属于各簇的**概率（软聚类）**。

**数学公式**

混合分布：

$$p(x) = \sum_{k=1}^{K} \pi_k \cdot \mathcal{N}(x \mid \mu_k, \Sigma_k)$$

其中 $\sum \pi_k = 1$。

**EM 算法**：
- **E 步**（期望）：计算后验概率（责任度）

  $$\gamma_{ik} = \frac{\pi_k \cdot \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_j \pi_j \cdot \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}$$

- **M 步**（最大化）：更新参数

  $$\mu_k = \frac{\sum_i \gamma_{ik} x_i}{\sum_i \gamma_{ik}}$$
  $$\Sigma_k = \frac{\sum_i \gamma_{ik} (x_i - \mu_k)(x_i - \mu_k)^T}{\sum_i \gamma_{ik}}$$
  $$\pi_k = \frac{1}{n}\sum_i \gamma_{ik}$$

**模型选择**：用 BIC（Bayesian Information Criterion）比较不同 $K$ 值的模型质量。

$$\text{BIC} = -2\ln\mathcal{L} + p\ln n$$

其中 $\mathcal{L}$ 是似然函数，$p$ 是参数数量。

**Python 核心代码**

```python
from sklearn.mixture import GaussianMixture

class GMMClusterer(BaseClusterer):
    def fit(self, data: np.ndarray):
        data = ensure_2d(data)
        self._model = GaussianMixture(
            n_components=self._params["n_components"],
            covariance_type=self._params["covariance_type"],
            max_iter=self._params["max_iter"],
            n_init=self._params["n_init"],
        )
        self._model.fit(data)
        self._labels_ = self._model.predict(data)
        # 额外输出：概率矩阵、BIC、AIC
        self._probabilities = self._model.predict_proba(data)
        self._bic = self._model.bic(data)
        self._aic = self._model.aic(data)
        return self

    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        """返回每个样本属于各簇的概率 (n_samples, n_components)"""
        return self._model.predict_proba(ensure_2d(data))
```

**特点**

- ✅ **概率输出**：知道样本属于各簇的置信度
- ✅ 椭圆簇（`covariance_type='full'`），比 KMeans 的球形更灵活
- ✅ 通过 BIC/AIC 辅助选择最佳 $K$
- ✅ 多次随机重启（`n_init`）避免局部最优
- ⚠️ 需预设 $K$
- ⚠️ 参数多（$K$ 个均值 + 协方差 + 权重），样本少时容易过拟合
- ⚠️ 对初始值敏感

---

## 附录 C：算法选择指南

### 检测算法选择

| 场景 | 推荐算法 |
|------|----------|
| 数据量大（>10万样本），高维 | **Isolation Forest** |
| 数据量适中，需要灵活边界 | **One-Class SVM** |
| 数据接近高斯分布 | **Elliptic Envelope** |
| 存在不同密度区域 | **LOF** |
| 复杂非线性模式，有 GPU | **AutoEncoder** |
| 快速基线 | **Isolation Forest** + **LOF** 组合 |

### 聚类算法选择

| 场景 | 推荐算法 |
|------|----------|
| 已知簇数，球形簇 | **KMeans**（最快） |
| 已知簇数，椭圆簇，需要概率 | **GMM** |
| 未知簇数，任意形状 | **DBSCAN** |
| 有噪声点 | **DBSCAN** |
| 需要软分配 + BIC/AIC 辅助比较 K | **GMM** |

---

## 附录 D：算法复杂度一览

| 算法 | 训练 | 预测 | 内存 |
|------|------|------|------|
| Isolation Forest | $O(n \log n)$ | $O(\log n)$ | $O(n)$ |
| One-Class SVM | $O(n^2)$ ~ $O(n^3)$ | $O(n_{sv})$ | $O(n^2)$ |
| AutoEncoder | $O(n \cdot \text{epochs})$ | $O(1)$ | $O(\text{params})$ |
| LOF | $O(n^2 \log n)$ | — | $O(n^2)$ |
| Elliptic Envelope | $O(n^3)$ | $O(1)$ | $O(n^2)$ |
| KMeans | $O(n K d i)$ | $O(K d)$ | $O(n)$ |
| DBSCAN | $O(n \log n)$ | — | $O(n)$ |
| GMM | $O(n K d^2 i)$ | $O(K d^2)$ | $O(K d^2)$ |

> $n$=样本数，$d$=特征数，$K$=簇数，$i$=迭代次数，$n_{sv}$=支持向量数
