# 系统设计文档 — 无监督信号分析工具

> **架构师**：Bob | **项目**：signal_unsupervised_analyzer | **技术栈**：PyQt6 + Python 3.10+

---

## Part A: 系统设计

### 1. 实现方案与框架选型

#### 1.1 核心技术挑战

| 挑战 | 描述 | 应对策略 |
|------|------|----------|
| **百万级数据点渲染** | 时域波形在百万点以上时 Matplotlib 渲染性能急剧下降 | 自适应降采样 + PyQtGraph 补充（大数据量时切换）、LOD 策略 |
| **长信号滑动窗口检测** | 百万点信号按窗口切分成千上万个片段进行异常检测 | 批量预测优化、窗口特征缓存、多线程隔离 UI 线程 |
| **多算法集成** | ≥3 种检测算法 + ≥2 种聚类算法统一管理 | 策略模式 + 抽象基类，统一接口 `fit`/`predict`/`fit_predict` |
| **PyQt 与 Matplotlib 集成** | Matplotlib 嵌入 PyQt 需要正确的事件循环和内存管理 | `FigureCanvasQTAgg` + `NavigationToolbar2QT`，及时 `cla()` 释放 |
| **多通道独立/合并切换** | 用户随时切换分析模式 | ChannelModel 管理状态，AnalysisController 根据模式分流 |
| **AutoEncoder 训练** | PyTorch 模型训练耗时，不能阻塞 UI | `QThread` + `QWorker`，训练进度信号回传 UI |

#### 1.2 框架选型

| 用途 | 选型 | 版本 | 理由 |
|------|------|------|------|
| **GUI 框架** | PyQt6 | ≥6.5.0 | 成熟稳定，Qt 生态完善，信号/槽机制天然适合 MVC |
| **数值计算** | NumPy | ≥1.24.0 | 信号处理核心，所有数据载体 |
| **科学计算** | SciPy | ≥1.10.0 | FFT、信号处理（detrend, resample） |
| **数据处理** | Pandas | ≥2.0.0 | 结果表格管理、CSV 导入导出 |
| **可视化** | Matplotlib | ≥3.7.0 | 嵌入 PyQt，时域图/频谱图/散点图 |
| **机器学习** | scikit-learn | ≥1.3.0 | IsolationForest, OneClassSVM, KMeans, DBSCAN, TSNE, PCA |
| **深度学习** | PyTorch | ≥2.0.0 | AutoEncoder 实现（CPU 模式，桌面应用） |
| **高性能绘图** | pyqtgraph | ≥0.13.0 | 大数据量时域波形的备选渲染引擎（百万点场景） |
| **MAT 文件** | h5py | ≥3.9.0 | .mat v7.3 格式支持 |
| **报告模板** | Jinja2 | ≥3.1.0 | HTML 报告模板渲染 |
| **配置管理** | PyYAML | ≥6.0 | 默认参数和用户配置持久化 |

#### 1.3 架构模式

采用 **MVC + 分层架构**：

```
┌─────────────────────────────────────────────┐
│                  Views (PyQt6)               │
│  MainWindow / NavigationBar / ImportView     │
│  PreviewView / ResultView / ClusterView      │
├─────────────────────────────────────────────┤
│               Controllers                    │
│  AppController / AnalysisController          │
│  ExportController                            │
├─────────────────────────────────────────────┤
│                 Models                       │
│  AnalysisModel / ChannelModel / ProjectModel │
├─────────────────────────────────────────────┤
│            Core & Algorithms                 │
│  SignalData / SignalIO / Preprocessor        │
│  Detectors / Clusterers / FeatureExtractor   │
└─────────────────────────────────────────────┘
```

- **Views** 仅负责渲染和用户交互，不包含业务逻辑
- **Controllers** 协调 Model 和 View，管理分析工作流
- **Models** 持有应用状态和数据
- **Core & Algorithms** 纯计算层，与 PyQt 完全解耦，可独立测试

---

### 2. 文件列表

```
signal_unsupervised_analyzer/
│
├── requirements.txt                     # 依赖包列表
├── setup.py                             # 项目安装配置
├── main.py                              # 应用入口
│
├── config/
│   ├── __init__.py
│   ├── settings.py                      # 全局配置单例
│   └── defaults.yaml                    # 算法默认参数
│
├── core/
│   ├── __init__.py
│   ├── signal_data.py                   # SignalData — 核心数据类
│   ├── signal_io.py                     # SignalIO — 文件读写
│   └── preprocessing.py                 # Preprocessor — 信号预处理
│
├── algorithms/
│   ├── __init__.py
│   ├── base_detector.py                 # BaseDetector — 检测器抽象基类
│   ├── isolation_forest.py              # IsolationForestDetector
│   ├── one_class_svm.py                 # OneClassSVMDetector
│   ├── autoencoder_detector.py          # AutoEncoderDetector (P1)
│   ├── lof_detector.py                  # LOFDetector
│   ├── elliptic_envelope.py             # EllipticEnvelopeDetector
│   ├── base_clusterer.py                # BaseClusterer — 聚类器抽象基类
│   ├── kmeans_clusterer.py              # KMeansClusterer (P1)
│   ├── dbscan_clusterer.py              # DBSCANClusterer (P1)
│   ├── gmm_clusterer.py                 # GMMClusterer
│   └── feature_extractor.py             # FeatureExtractor — 特征提取
│
├── models/
│   ├── __init__.py
│   ├── analysis_model.py                # AnalysisModel — 分析状态中心
│   ├── channel_model.py                 # ChannelModel — 多通道管理
│   └── project_model.py                 # ProjectModel — 项目/会话管理
│
├── views/
│   ├── __init__.py
│   ├── main_window.py                   # MainWindow — 主窗口框架
│   ├── navigation_bar.py                # NavigationBar — 左侧导航栏
│   ├── import_view.py                   # ImportView — 文件导入区
│   ├── preview_view.py                  # PreviewView — 预览区容器
│   ├── time_domain_plot.py              # TimeDomainPlot — 时域波形图
│   ├── spectrum_plot.py                 # SpectrumPlot — FFT 频谱图
│   ├── toolbar_view.py                  # ToolbarView — 工具栏
│   ├── result_view.py                   # ResultView — 检测结果看板
│   ├── cluster_view.py                  # ClusterView — 聚类可视化 (P1)
│   ├── param_panel.py                   # ParamPanel — 算法参数面板 (P1)
│   └── status_bar.py                    # StatusBar — 状态栏
│
├── controllers/
│   ├── __init__.py
│   ├── app_controller.py                # AppController — 主控制器
│   ├── analysis_controller.py           # AnalysisController — 分析流程控制
│   └── export_controller.py             # ExportController — 导出控制
│
├── report/
│   ├── __init__.py
│   ├── html_report.py                   # HtmlReportGenerator — HTML 报告 (P1)
│   └── templates/
│       ├── base.html                    # 报告基础模板
│       └── report.html                  # 分析报告模板
│
└── utils/
    ├── __init__.py
    ├── constants.py                     # 全局常量定义
    ├── logger.py                        # 日志配置
    └── i18n.py                          # 国际化准备（P2 用）
```

**文件总数**：约 38 个文件（含 `__init__.py`）

---

### 3. 数据结构与接口设计

#### 3.1 类图

```mermaid
classDiagram
    direction TB

    %% ── 核心数据层 ──
    class SignalData {
        +ndarray data
        +float fs
        +list~str~ channel_names
        +ndarray time_axis
        +dict metadata
        +__init__(data, fs, channel_names, metadata)
        +load_from_file(filepath)$ SignalData
        +get_channel(idx) ndarray
        +get_segment(start, end) SignalData
        +downsample(factor) SignalData
        +to_dataframe() DataFrame
        +n_channels int
        +n_samples int
        +duration float
    }

    class SignalIO {
        +load_mat(filepath)$ SignalData
        +load_csv(filepath)$ SignalData
        +load_txt(filepath)$ SignalData
        +save_csv(data, filepath)$ void
        +supported_formats()$ list~str~
    }

    class Preprocessor {
        +dict config
        +detrend(data, method) ndarray
        +normalize(data, method) ndarray
        +downsample(data, factor) ndarray
        +pipeline(data, steps) ndarray
        +get_default_config()$ dict
    }

    %% ── 算法层 ──
    class BaseDetector {
        <<abstract>>
        +dict params
        +ndarray labels_
        +ndarray scores_
        +fit(data) void*
        +predict(data) ndarray*
        +fit_predict(data) ndarray
        +get_params() dict
        +set_params(**kwargs) void
    }

    class IsolationForestDetector {
        +int n_estimators
        +float contamination
        +fit(data) void
        +predict(data) ndarray
    }

    class OneClassSVMDetector {
        +str kernel
        +float nu
        +fit(data) void
        +predict(data) ndarray
    }

    class AutoEncoderDetector {
        +list~int~ hidden_dims
        +float learning_rate
        +int epochs
        +int batch_size
        +Module model_
        +fit(data) void
        +predict(data) ndarray
        +get_reconstruction_error(data) ndarray
    }

    class BaseClusterer {
        <<abstract>>
        +dict params
        +ndarray labels_
        +ndarray centers_
        +fit(features) void*
        +predict(features) ndarray*
        +fit_predict(features) ndarray
        +get_params() dict
        +set_params(**kwargs) void
    }

    class KMeansClusterer {
        +int n_clusters
        +fit(features) void
        +predict(features) ndarray
    }

    class DBSCANClusterer {
        +float eps
        +int min_samples
        +fit(features) void
        +predict(features) ndarray
    }

    class FeatureExtractor {
        +list~str~ feature_names
        +extract_statistical(data) ndarray
        +extract_fft(data, fs) ndarray
        +extract_wavelet(data) ndarray
        +extract_all(data, fs) ndarray
        +get_feature_names() list~str~
    }

    %% ── 数据模型层 ──
    class AnalysisModel {
        +list~SignalData~ signals
        +dict detection_results
        +dict clustering_results
        +str analysis_mode
        +str granularity
        +add_signal(SignalData) void
        +remove_signal(idx) void
        +set_detection_result(alg, result) void
        +set_clustering_result(alg, result) void
        +get_anomaly_indices() list
        +clear() void
        +changed QtCore.pyqtSignal
    }

    class ChannelModel {
        +int n_channels
        +int active_channel
        +str analysis_mode
        +list~str~ channel_labels
        +set_mode(mode) void
        +get_active_label() str
        +mode_changed QtCore.pyqtSignal
    }

    class ProjectModel {
        +str project_name
        +datetime created_at
        +list~str~ history
        +save_session(path) void
        +load_session(path) void
    }

    %% ── 视图层 ──
    class MainWindow {
        +NavigationBar nav_bar
        +QStackedWidget workspace
        +ImportView import_view
        +PreviewView preview_view
        +ToolbarView toolbar_view
        +ResultView result_view
        +ClusterView cluster_view
        +ParamPanel param_panel
        +StatusBar status_bar
        +setup_ui() void
        +switch_view(index) void
        +show_status(msg, timeout) void
    }

    class NavigationBar {
        +QPushButton btn_import
        +QPushButton btn_preview
        +QPushButton btn_analysis
        +QPushButton btn_results
        +QPushButton btn_cluster
        +view_changed QtCore.pyqtSignal(int)
    }

    class ImportView {
        +QListWidget file_list
        +QPushButton btn_browse
        +QPushButton btn_batch
        +QComboBox channel_selector
        +files_added QtCore.pyqtSignal(list)
    }

    class PreviewView {
        +TimeDomainPlot time_plot
        +SpectrumPlot spectrum_plot
        +QSplitter splitter
        +set_signal(SignalData) void
    }

    class TimeDomainPlot {
        +FigureCanvas canvas
        +plot(signal, channel_idx) void
        +add_anomaly_regions(intervals, channel_idx) void
        +set_cursor_line(x) void
        +clear() void
        +enable_zoom_pan() void
    }

    class SpectrumPlot {
        +FigureCanvas canvas
        +plot_fft(signal, channel_idx) void
        +set_scale(log_x, log_y) void
        +clear() void
    }

    class ToolbarView {
        +QComboBox detector_selector
        +QComboBox clusterer_selector
        +QPushButton btn_preprocess
        +QPushButton btn_detect
        +QPushButton btn_cluster
        +QPushButton btn_report
        +QPushButton btn_export
        +detect_requested QtCore.pyqtSignal(str)
        +cluster_requested QtCore.pyqtSignal(str)
        +report_requested QtCore.pyqtSignal()
        +export_requested QtCore.pyqtSignal()
    }

    class ResultView {
        +QTableWidget anomaly_table
        +QFrame stats_cards
        +update_results(detection_result) void
        +update_stats(n_anomalies, ratio, segments) void
    }

    class ClusterView {
        +FigureCanvas canvas
        +QComboBox vis_method
        +plot_tsne(features, labels) void
        +plot_pca(features, labels) void
        +highlight_cluster(cluster_id) void
    }

    class ParamPanel {
        +QScrollArea param_area
        +QFormLayout form_layout
        +build_for_algorithm(alg_type, alg_name) void
        +get_current_params() dict
        +params_changed QtCore.pyqtSignal(dict)
    }

    class StatusBar {
        +QLabel message_label
        +QProgressBar progress
        +show_message(msg, timeout) void
        +show_progress(value) void
    }

    %% ── 控制器层 ──
    class AppController {
        +AnalysisModel model
        +SignalIO io_handler
        +Preprocessor preprocessor
        +dict~str,BaseDetector~ detectors
        +dict~str,BaseClusterer~ clusterers
        +FeatureExtractor feature_extractor
        +import_files(filepaths) void
        +set_channel_mode(mode) void
        +run_preprocessing(config) void
        +run_detection(algorithm, params) void
        +run_clustering(algorithm, params) void
        +generate_report(filepath) void
        +export_results(filepath) void
    }

    class AnalysisController {
        +QThread worker_thread
        +run_detection_async(detector, data) void
        +run_clustering_async(clusterer, features) void
        +detection_finished QtCore.pyqtSignal(dict)
        +clustering_finished QtCore.pyqtSignal(dict)
        +progress_updated QtCore.pyqtSignal(int)
    }

    class ExportController {
        +export_detection_csv(model, filepath) void
        +export_cluster_csv(model, filepath) void
    }

    class HtmlReportGenerator {
        +Jinja2Environment env
        +generate(model, filepath) void
        +embed_figure_as_base64(fig) str
        +render_section(template, context) str
    }

    %% ── 继承关系 ──
    BaseDetector <|-- IsolationForestDetector
    BaseDetector <|-- OneClassSVMDetector
    BaseDetector <|-- AutoEncoderDetector
    BaseClusterer <|-- KMeansClusterer
    BaseClusterer <|-- DBSCANClusterer

    %% ── 关联关系 ──
    SignalData ..> SignalIO : «creates»
    AnalysisModel o-- SignalData : contains
    AppController --> AnalysisModel : owns
    AppController --> SignalIO : uses
    AppController --> Preprocessor : uses
    AppController --> BaseDetector : manages
    AppController --> BaseClusterer : manages
    AppController --> FeatureExtractor : uses
    AppController --> HtmlReportGenerator : uses
    AppController --> AnalysisController : delegates
    AppController --> ExportController : delegates
    MainWindow --> AppController : observes
    PreviewView --> SignalData : renders
    TimeDomainPlot --> SignalData : renders
    SpectrumPlot --> SignalData : renders
    ResultView --> AnalysisModel : displays
    ClusterView --> AnalysisModel : displays
    ParamPanel --> BaseDetector : configures
    ParamPanel --> BaseClusterer : configures
```

---

### 4. 程序调用流程

#### 4.1 完整分析流程

```mermaid
sequenceDiagram
    actor User
    participant ImportView
    participant AppController
    participant SignalIO
    participant AnalysisModel
    participant PreviewView
    participant TimeDomainPlot
    participant SpectrumPlot
    participant ToolbarView
    participant AnalysisController
    participant Preprocessor
    participant IsolationForestDetector
    participant FeatureExtractor
    participant KMeansClusterer
    participant ResultView
    participant ClusterView
    participant HtmlReportGenerator

    %% ── 阶段 1：导入 ──
    rect rgb(240, 248, 255)
        Note over User,AnalysisModel: 阶段 1 — 文件导入
        User->>ImportView: 选择文件 (.mat/.csv/.txt)
        ImportView->>AppController: import_files(filepaths)
        AppController->>SignalIO: load_csv(filepath)
        SignalIO-->>AppController: SignalData 实例
        AppController->>AnalysisModel: add_signal(signal)
        AnalysisModel-->>AppController: changed 信号
        AppController->>PreviewView: set_signal(signal)
        PreviewView->>TimeDomainPlot: plot(signal, channel=0)
        PreviewView->>SpectrumPlot: plot_fft(signal, channel=0)
    end

    %% ── 阶段 2：异常检测 ──
    rect rgb(255, 248, 240)
        Note over User,ResultView: 阶段 2 — 异常检测
        User->>ToolbarView: 选择检测算法 + 点击"检测"
        ToolbarView->>AppController: run_detection("isolation_forest", params)
        AppController->>FeatureExtractor: extract_all(channel_data, fs)
        FeatureExtractor-->>AppController: feature_matrix
        AppController->>AnalysisController: run_detection_async(detector, feature_matrix)
        AnalysisController->>IsolationForestDetector: fit_predict(feature_matrix)
        IsolationForestDetector-->>AnalysisController: labels, scores
        AnalysisController-->>AppController: detection_finished(result)
        AppController->>AnalysisModel: set_detection_result("isolation_forest", result)
        AppController->>ResultView: update_results(result)
        AppController->>TimeDomainPlot: add_anomaly_regions(anomaly_intervals)
    end

    %% ── 阶段 3：聚类 ──
    rect rgb(240, 255, 240)
        Note over User,ClusterView: 阶段 3 — 聚类分类
        User->>ToolbarView: 选择聚类算法 + 点击"聚类"
        ToolbarView->>AppController: run_clustering("kmeans", params)
        AppController->>FeatureExtractor: extract_all(channel_data, fs)
        FeatureExtractor-->>AppController: feature_matrix
        AppController->>AnalysisController: run_clustering_async(clusterer, features)
        AnalysisController->>KMeansClusterer: fit_predict(features)
        KMeansClusterer-->>AnalysisController: labels
        AnalysisController-->>AppController: clustering_finished(result)
        AppController->>AnalysisModel: set_clustering_result("kmeans", result)
        AppController->>ClusterView: plot_tsne(features, labels)
    end

    %% ── 阶段 4：报告 ──
    rect rgb(255, 240, 255)
        Note over User,HtmlReportGenerator: 阶段 4 — 报告生成
        User->>ToolbarView: 点击"生成报告"
        ToolbarView->>AppController: generate_report(save_path)
        AppController->>HtmlReportGenerator: generate(model, save_path)
        HtmlReportGenerator-->>AppController: report_path
        AppController-->>User: 报告已保存提示
    end
```

#### 4.2 多通道切换流程

```mermaid
sequenceDiagram
    actor User
    participant ImportView
    participant ChannelModel
    participant AppController
    participant TimeDomainPlot
    participant SpectrumPlot

    User->>ImportView: 切换通道下拉框 (Channel 2)
    ImportView->>ChannelModel: set_active_channel(2)
    ChannelModel->>AppController: mode_changed 信号
    AppController->>TimeDomainPlot: plot(signal, channel_idx=2)
    AppController->>SpectrumPlot: plot_fft(signal, channel_idx=2)
```

---

### 5. 待明确事项

| # | 事项 | 当前假设 |
|---|------|----------|
| 1 | `.txt` 文件格式约定 | 假设为纯数值文本，空格/逗号分隔，第一列时间（可选），其余为通道 |
| 2 | 批量导入文件是否有相同采样率约束 | 假设不强制，每个文件独立存储 `fs`，分析时提示用户 |
| 3 | AutoEncoder 网络结构是否固定 | 假设提供默认结构 `[n_features, 64, 32, 16, 32, 64, n_features]`，用户可在参数面板调整 |
| 4 | HTML 报告是否需要嵌入交互式图表 | 假设使用静态图片（Matplotlib 导出 base64 嵌入），不引入 JS 图表库 |
| 5 | 滑动窗口重叠率 | 假设默认 50% overlap，在配置文件中可调 |
| 6 | 异常检测阈值（contamination）默认值 | 假设 Isolation Forest 默认 `auto`，One-Class SVM 默认 `nu=0.05` |
| 7 | 中文界面是否为默认语言 | 假设默认中文，i18n 基础设施预留但 P0/P1 不实现完整切换 |

---

## Part B: 任务分解

### 6. 依赖包列表

```
# requirements.txt — signal_unsupervised_analyzer
numpy>=1.24.0,<2.0.0
scipy>=1.10.0,<1.12.0
pandas>=2.0.0,<2.2.0
matplotlib>=3.7.0,<3.9.0
scikit-learn>=1.3.0,<1.4.0
PyQt6>=6.5.0,<6.7.0
pyqtgraph>=0.13.0,<0.14.0
h5py>=3.9.0,<3.11.0
torch>=2.0.0,<2.2.0
Jinja2>=3.1.0,<3.2.0
PyYAML>=6.0,<7.0
```

---

### 7. 任务列表

> **说明**：P0 功能在 T01–T05 中全部覆盖；P1 功能标注在对应任务中。P2 不在本次任务分解范围内。

---

#### T01：项目基础设施

| 字段 | 内容 |
|------|------|
| **Task ID** | T01 |
| **Task Name** | 项目基础设施（配置、入口、主窗口骨架） |
| **Source Files** | `requirements.txt`, `setup.py`, `main.py`, `config/__init__.py`, `config/settings.py`, `config/defaults.yaml`, `views/__init__.py`, `views/main_window.py`, `views/navigation_bar.py`, `views/status_bar.py`, `utils/__init__.py`, `utils/constants.py`, `utils/logger.py` |
| **Dependencies** | 无 |
| **Priority** | P0 |
| **描述** | 搭建整个项目的工程骨架。包含：依赖声明、项目安装配置、应用入口（QApplication 启动）、主窗口框架（左侧 60px 导航 + QStackedWidget 工作区占位）、左侧导航栏（5 个图标按钮切换视图）、状态栏（消息 + 进度条）、全局配置系统（YAML + Python 单例）、日志系统、常量定义。所有视图占位页面使用空白 QWidget。 |

---

#### T02：核心数据层

| 字段 | 内容 |
|------|------|
| **Task ID** | T02 |
| **Task Name** | 核心数据层（信号数据模型、IO、预处理） |
| **Source Files** | `core/__init__.py`, `core/signal_data.py`, `core/signal_io.py`, `core/preprocessing.py`, `models/__init__.py`, `models/analysis_model.py`, `models/channel_model.py`, `models/project_model.py` |
| **Dependencies** | T01 |
| **Priority** | P0 |
| **描述** | 实现核心数据结构和模型层。`SignalData`：统一的多通道信号数据容器（NumPy 载体），支持通道索引、时间轴生成、降采样、分段，以及 `load_from_file` 静态工厂方法（自动识别格式委托 SignalIO）。`SignalIO`：支持 `.mat`（v5/v7.3）、`.csv`、`.txt` 的读取，以及 CSV 导出。`Preprocessor`：去趋势（linear/constant）、归一化（minmax/zscore）、降采样（decimate/resample）、管道执行。`AnalysisModel`：分析状态中心，承载信号列表、检测结果字典、聚类结果字典，发出 PyQt 信号通知 UI 更新。`ChannelModel`：多通道状态管理（独立/合并模式切换）。`ProjectModel`：会话元信息管理。 |

---

#### T03：核心算法层

| 字段 | 内容 |
|------|------|
| **Task ID** | T03 |
| **Task Name** | 核心算法层（异常检测 + 聚类 + 特征提取） |
| **Source Files** | `algorithms/__init__.py`, `algorithms/base_detector.py`, `algorithms/isolation_forest.py`, `algorithms/one_class_svm.py`, `algorithms/autoencoder_detector.py`, `algorithms/lof_detector.py`, `algorithms/elliptic_envelope.py`, `algorithms/base_clusterer.py`, `algorithms/kmeans_clusterer.py`, `algorithms/dbscan_clusterer.py`, `algorithms/gmm_clusterer.py`, `algorithms/feature_extractor.py` |
| **Dependencies** | T02 |
| **Priority** | P0（IsolationForest + OneClassSVM + FeatureExtractor 为 P0），P1（AutoEncoder + LOF + EllipticEnvelope + KMeans + DBSCAN + GMM 为 P1） |
| **描述** | 实现无监督异常检测与聚类算法封装。`BaseDetector`：抽象基类，定义 `fit`/`predict`/`fit_predict` 统一接口，`labels_` 和 `scores_` 属性。`IsolationForestDetector`：封装 sklearn IsolationForest，支持 contamination 和 n_estimators 参数。`OneClassSVMDetector`：封装 sklearn OneClassSVM，支持 kernel 和 nu 参数。`AutoEncoderDetector`（P1）：PyTorch 实现，基于重构误差阈值判定异常。`LOFDetector`：封装 sklearn LocalOutlierFactor。`EllipticEnvelopeDetector`：封装 sklearn EllipticEnvelope。`BaseClusterer`：抽象基类，定义聚类统一接口。`KMeansClusterer`（P1）：封装 sklearn KMeans。`DBSCANClusterer`（P1）：封装 sklearn DBSCAN。`GMMClusterer`：封装 sklearn GaussianMixture，输出概率矩阵、BIC 和 AIC。`FeatureExtractor`：提取 13 个时域特征 + 6 个频域特征，形成 19 维特征矩阵，用于检测和聚类输入。所有算法类独立于 PyQt，仅依赖 NumPy/sklearn/PyTorch。 |

---

#### T04：可视化视图层

| 字段 | 内容 |
|------|------|
| **Task ID** | T04 |
| **Task Name** | 可视化视图层（导入、预览、结果看板、参数面板） |
| **Source Files** | `views/import_view.py`, `views/preview_view.py`, `views/time_domain_plot.py`, `views/spectrum_plot.py`, `views/toolbar_view.py`, `views/result_view.py`, `views/cluster_view.py`, `views/param_panel.py` |
| **Dependencies** | T02, T03 |
| **Priority** | P0（ImportView, PreviewView, TimeDomainPlot, SpectrumPlot, ToolbarView, ResultView 为 P0），P1（ClusterView, ParamPanel 为 P1） |
| **描述** | 实现全部 UI 视图组件。`ImportView`：文件选择对话框 + 已导入文件列表 + 通道下拉选择器，支持单文件导入（P0）和批量导入（P1）。`PreviewView`：QSplitter 水平分割，左侧 `TimeDomainPlot`、右侧 `SpectrumPlot`，信号变换时联动更新。`TimeDomainPlot`：Matplotlib FigureCanvasQTAgg 嵌入，支持缩放/平移（NavigationToolbar）、光标线取值、异常区间高亮标注（红色半透明区域）、大数据量时自动降采样渲染。`SpectrumPlot`：FFT 幅度谱，双对数/线性坐标切换（右键菜单），峰值标注。`ToolbarView`：算法选择下拉框 + 操作按钮组（预处理/检测/聚类/报告/导出），发出对应 PyQt 信号。`ResultView`：QTableWidget 异常列表（段号、起止时间、异常分数、类型）+ 统计卡片（异常比例、总段数、异常段数）。`ClusterView`（P1）：Matplotlib 嵌入，t-SNE/PCA 散点图，按聚类标签着色，支持图例交互。`ParamPanel`（P1）：动态表单，根据选中算法生成参数输入控件，修改后发出信号。 |

---

#### T05：控制器集成与报告

| 字段 | 内容 |
|------|------|
| **Task ID** | T05 |
| **Task Name** | 控制器集成、报告生成与导出 |
| **Source Files** | `controllers/__init__.py`, `controllers/app_controller.py`, `controllers/import_controller.py`, `controllers/detect_controller.py`, `controllers/cluster_controller.py`, `controllers/report_controller.py`, `controllers/analysis_controller.py`, `controllers/export_controller.py`, `report/__init__.py`, `report/html_report.py`, `report/templates/base.html`, `report/templates/report.html`, `utils/i18n.py` |
| **Dependencies** | T03, T04 |
| **Priority** | P0（AppController, ExportController, export_csv 为 P0），P1（AnalysisController 异步线程, HtmlReportGenerator, i18n 基础设施为 P1） |
| **描述** | 将所有模块串联为可运行应用。`AppController`：组合各业务控制器并连接 PyQt 信号/槽，实现 `import_files` → `run_detection` → `run_clustering` → `generate_report` 完整工作流。`ImportController`、`DetectController`、`ClusterController`、`ReportController` 分别负责导入、检测、聚类和报告/导出。`AnalysisController`（P1）：使用 QThread 将耗时的检测/聚类计算移到后台线程，通过信号回传进度和结果，防止 UI 冻结。`ExportController`：结果 CSV 导出，包含通道名、时间段、异常分数、聚类标签等列。`HtmlReportGenerator`（P1）：Jinja2 模板引擎渲染 HTML 报告，包含概览、检测结果表格、聚类可视化图片（Matplotlib savefig → base64 嵌入）、特征贡献度排名和参数摘要。`i18n.py`：准备 `_()` 翻译函数框架，为 P2 中英文切换预留基础设施。 |

---

### 8. 共享知识

```
─────────────────────────────────────────────────────────────
  跨文件约定 (Shared Knowledge)
─────────────────────────────────────────────────────────────

[数据流]
  - 所有信号数据以 NumPy ndarray 形式传递，shape = (n_samples,) 或 (n_channels, n_samples)
  - SignalData 是唯一的数据载体类，控制器和视图之间传递 SignalData 引用
  - 检测/聚类结果以 dict 格式存储在 AnalysisModel 中：
    {
      "algorithm": "isolation_forest",
      "params": {...},
      "labels": np.array([...]),     # 1=异常, 0=正常
      "scores": np.array([...]),     # 异常分数
      "segments": [(start, end), ...] # 异常区间列表
    }

[命名规范]
  - 类名：PascalCase（SignalData, IsolationForestDetector）
  - 文件名：snake_case（signal_data.py, isolation_forest.py）
  - 方法名：snake_case（load_from_file, run_detection）
  - 私有属性：单下划线前缀（._model, ._cache）
  - PyQt 信号命名：动词过去式 + 下划线（detection_finished, files_added）

[PyQt 约定]
  - 所有耗时操作（>100ms）必须放到 QThread，不得阻塞主事件循环
  - 视图组件通过 pyqtSignal 向控制器通信，不直接调用控制器方法
  - MainWindow 是唯一顶层窗口，其他视图作为子 widget

[算法接口约定]
  - 所有检测器必须继承 BaseDetector，实现 fit() 和 predict()
  - 所有聚类器必须继承 BaseClusterer，实现 fit() 和 predict()
  - fit() 原地修改 labels_ 和 scores_ 属性
  - fit_predict() 是便捷方法：调用 fit() 后返回 labels_

[错误处理]
  - 文件 I/O 错误：弹出 QMessageBox 警告，不崩溃
  - 算法异常：捕获后写入日志 + StatusBar 显示错误消息
  - 空数据/无效参数：在控制器层做前置校验，提前返回

[日志]
  - 使用 Python logging 模块，格式："%(asctime)s [%(levelname)s] %(name)s: %(message)s"
  - 日志文件路径：~/.signal_analyzer/logs/
  - 重要操作（导入、检测、聚类、导出）记录 INFO 级别
```

---

### 9. 任务依赖图

```mermaid
graph TD
    T01["T01: 项目基础设施<br/>(配置/入口/主窗口骨架)"]
    T02["T02: 核心数据层<br/>(SignalData/IO/预处理/模型)"]
    T03["T03: 核心算法层<br/>(检测器/聚类器/特征提取)"]
    T04["T04: 可视化视图层<br/>(导入/预览/结果看板/参数面板)"]
    T05["T05: 控制器集成与报告<br/>(控制器/异步线程/HTML报告)"]

    T01 --> T02
    T02 --> T03
    T02 --> T04
    T03 --> T04
    T03 --> T05
    T04 --> T05

    style T01 fill:#e1f5fe,stroke:#0288d1
    style T02 fill:#fff3e0,stroke:#f57c00
    style T03 fill:#e8f5e9,stroke:#388e3c
    style T04 fill:#fce4ec,stroke:#d81b60
    style T05 fill:#f3e5f5,stroke:#7b1fa2
```

---

## 附录：P2 后续规划（不含任务分解）

| 需求 | 规划方向 |
|------|----------|
| P2-1 `.wav` 音频导入 | `scipy.io.wavfile` + `soundfile`，在 SignalIO 中扩展 |
| P2-2 GMM 聚类 | sklearn `GaussianMixture`，继承 BaseClusterer |
| P2-3 算法对比模式 | ResultView 增加多列对比表格，同时运行多个检测器 |
| P2-4 自定义信号截取 | TimeDomainPlot 增加区域选择交互（`SpanSelector`） |
| P2-5 历史分析记录 | ProjectModel 持久化，SQLite 存储历史分析参数和结果摘要 |
| P2-6 中英文界面切换 | 完善 i18n.py，使用 gettext 或 Qt Linguist |
