"""报告与导出功能控制器"""

import logging

from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QMessageBox, QFileDialog

from views.main_window import MainWindow
from report.html_report import ReportContext
from controllers.export_controller import ExportController

logger = logging.getLogger(__name__)


class ReportController(QObject):
    """负责 HTML 报告生成和 CSV 结果导出"""

    def __init__(self, main_window: MainWindow, models: dict, parent: QObject) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._settings = models["settings"]
        self._analysis_model = models["analysis"]
        self._project_model = models["project"]
        self._report_generator = models["report_generator"]
        self._export_ctrl: ExportController = models["export_controller"]
        self._import_ctrl = models["import_controller"]
        self._detect_ctrl = models.get("detect_controller")
        self._cluster_ctrl = models.get("cluster_controller")

        # 连接本域信号
        toolbar = main_window.toolbar_view
        toolbar.report_requested.connect(self.generate_report)
        toolbar.export_requested.connect(self.export_results)

    def generate_report(self) -> None:
        if not self._analysis_model.signals:
            QMessageBox.information(self._mw, "提示", "请先执行分析")
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self._mw, "保存报告", "analysis_report.html", "HTML 文件 (*.html)"
        )
        if not filepath:
            return

        try:
            signal_data = self._import_ctrl.get_active_signal()
            if signal_data is None:
                return

            preview = self._mw.preview_view
            context = ReportContext(
                filepath=filepath,
                signal_data=signal_data,
                results=self._detect_ctrl.current_results if self._detect_ctrl else {},
                time_figure=preview.time_plot.figure,
                spectrum_figure=preview.spectrum_plot.figure,
                cluster_figure=self._mw.cluster_view.figure,
                feature_contribution=(
                    self._cluster_ctrl.current_contribution
                    if self._cluster_ctrl else []
                ),
                params_summary={
                    "preprocessing": self._settings.get_preprocessing_params(),
                    "detection": self._settings.get_algorithm_params(
                        self._mw.toolbar_view.get_selected_detector()
                    ),
                },
            )
            self._report_generator.generate(context)

            self._mw.status_bar.show_message(f"报告已保存: {filepath}", 5000)
            self._project_model.add_history("生成报告", {"filepath": filepath})
            logger.info(f"报告生成: {filepath}")

        except Exception as e:
            logger.error(f"报告生成失败: {e}")
            QMessageBox.warning(self._mw, "报告生成失败", str(e))

    def export_results(self) -> None:
        if not self._analysis_model.signals:
            QMessageBox.information(self._mw, "提示", "请先执行分析")
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self._mw, "导出检测结果", "detection_results.csv", "CSV 文件 (*.csv)"
        )
        if not filepath:
            return

        try:
            self._export_ctrl.export_detection_csv(self._analysis_model, filepath)
            self._mw.status_bar.show_message(f"结果已导出: {filepath}", 5000)
            logger.info(f"结果导出: {filepath}")

        except Exception as e:
            logger.error(f"导出失败: {e}")
            QMessageBox.warning(self._mw, "导出失败", str(e))
