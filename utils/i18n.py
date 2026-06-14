"""国际化（i18n）框架

支持中/英文界面切换。在视图代码中用 _() 包裹所有用户可见文本。

用法:
    from utils.i18n import _, set_language, get_language
    label.setText(_("分析概览"))  # zh: 分析概览  en: Analysis Overview
"""

from typing import Any

_current_lang: str = "zh_CN"

# ---- 翻译字典 ----
_translations: dict[str, dict[str, str]] = {
    "zh_CN": {},
    "en_US": {
        # --- 应用 ---
        "信号无监督分析工具": "Signal Unsupervised Analyzer",
        "就绪 - 请导入信号文件": "Ready - Import a signal file",

        # --- 导航栏 ---
        "导入": "Import",
        "预览": "Preview",
        "分析": "Analysis",
        "结果": "Results",
        "聚类": "Clustering",

        # --- 导入页面 ---
        "添加文件": "Add Files",
        "批量导入": "Batch Import",
        "清空列表": "Clear List",
        "支持 .mat、.csv、.txt、.wav、.parquet 格式。可选择单个文件或批量导入。":
            "Supports .mat, .csv, .txt, .wav, .parquet formats. Single file or batch import.",
        "通道选择": "Channel",
        "文件列表": "File List",
        "文件名": "Filename",
        "通道数": "Channels",
        "采样率": "Sample Rate",
        "时长": "Duration",
        "操作": "Action",

        # --- 预览页面 ---
        "编辑参数": "Edit Params",
        "特征选择": "Feature Select",
        "文件:": "File:",
        "通道:": "Channel:",
        "采样率:": "Sample Rate:",
        "时长:": "Duration:",
        "窗口:": "Window:",
        "重叠:": "Overlap:",
        "步长:": "Step:",
        "时域波形": "Time Domain",
        "频谱图": "Spectrum",

        # --- 分析页面 ---
        "分析概览": "Analysis Overview",
        "数据信息": "Data Info",
        "预处理参数": "Preprocessing Params",
        "异常检测": "Anomaly Detection",
        "聚类分析": "Cluster Analysis",
        "特征贡献度排名": "Feature Contribution Ranking",
        "去查看结果": "View Results",
        "去查看聚类": "View Clusters",
        "已执行": "Completed",
        "未执行": "Not Run",
        "算法：": "Algorithm: ",
        "异常点：": "Anomalies: ",
        "聚类数：": "Clusters: ",

        # --- 工具栏 ---
        "执行检测": "Run Detection",
        "执行聚类": "Run Clustering",
        "预处理": "Preprocess",
        "生成报告": "Generate Report",
        "导出结果": "Export Results",
        "参数": "Params",

        # --- 参数面板 ---
        "算法参数": "Algorithm Params",
        "应用参数": "Apply Params",
        "无可用参数": "No parameters available",

        # --- 预处理对话框 ---
        "预处理参数设置": "Preprocessing Settings",
        "窗口大小:": "Window Size:",
        "重叠率:": "Overlap Ratio:",
        "确定": "OK",
        "取消": "Cancel",

        # --- 特征选择对话框 ---
        "全选": "Select All",
        "取消全选": "Deselect All",
        "时域": "Time Domain",
        "频域": "Frequency Domain",

        # --- 结果页面 ---
        "异常检测结果": "Anomaly Detection Results",
        "异常点列表": "Anomaly List",
        "时间": "Time",
        "异常分数": "Anomaly Score",
        "区间": "Interval",

        # --- 状态消息 ---
        "导入成功:": "Import success:",
        "检测完成:": "Detection done:",
        "聚类完成:": "Clustering done:",
        "预处理完成（原始数据已保留）": "Preprocessing complete (original data preserved)",
        "预处理参数已更新:": "Preprocessing params updated:",
        "特征选择已更新:": "Feature selection updated:",
        "参数已更新": "Params updated",
        "报告已保存:": "Report saved:",
        "结果已导出:": "Results exported:",
        "正在提取特征...": "Extracting features...",
        "正在执行": "Running",
        "异常检测...": "anomaly detection...",
        "聚类...": "clustering...",

        # --- 对话框 ---
        "提示": "Info",
        "导入失败": "Import Failed",
        "预处理失败": "Preprocessing Failed",
        "分析错误": "Analysis Error",
        "报告生成失败": "Report Generation Failed",
        "导出失败": "Export Failed",
        "请先导入信号文件": "Please import a signal file first",
        "请先执行分析": "Please run analysis first",
        "保存报告": "Save Report",
        "导出检测结果": "Export Detection Results",
        "HTML 文件": "HTML File",
        "CSV 文件": "CSV File",

        # --- 聚类视图 ---
        "聚类结果": "Clustering Results",
        "噪声点": "Noise Points",
        "降维方法:": "Method:",
        "PCA": "PCA",
        "t-SNE": "t-SNE",

        # --- 报告 ---
        "信号分析报告": "Signal Analysis Report",
        "检测算法": "Detection Algorithm",
        "异常点数量": "Anomaly Count",
        "聚类算法": "Clustering Algorithm",
        "聚类数量": "Cluster Count",
        "参数摘要": "Parameter Summary",
        "分析概览": "Analysis Overview",
    },
}


def set_language(lang: str) -> None:
    """设置当前语言

    Args:
        lang: 语言代码 'zh_CN' | 'en_US'
    """
    global _current_lang
    if lang in _translations:
        _current_lang = lang


def get_language() -> str:
    """获取当前语言代码"""
    return _current_lang


def _(text: str, *args: Any, **kwargs: Any) -> str:
    """翻译函数

    在当前语言字典中查找翻译，未找到则返回原文。
    支持 str.format() 风格参数。

    Example:
        >>> set_language("en_US")
        >>> _("聚类分析")
        'Cluster Analysis'
        >>> _("共 {count} 个异常点", count=5)
        '5 anomaly points'
    """
    lang_dict = _translations.get(_current_lang, {})
    translated = lang_dict.get(text, text)

    if args or kwargs:
        try:
            translated = translated.format(*args, **kwargs)
        except (KeyError, IndexError):
            pass

    return translated


def add_translation(lang: str, source: str, target: str) -> None:
    """添加翻译条目（扩展接口）"""
    if lang not in _translations:
        _translations[lang] = {}
    _translations[lang][source] = target
