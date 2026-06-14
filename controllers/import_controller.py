"""导入功能控制器"""

import logging

from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QMessageBox

from core.signal_data import SignalData
from views.main_window import MainWindow

logger = logging.getLogger(__name__)


class ImportController(QObject):
    """负责信号文件导入和通道管理"""

    def __init__(self, main_window: MainWindow, models: dict, parent: QObject) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._analysis_model = models["analysis"]
        self._channel_model = models["channel"]
        self._project_model = models["project"]
        self._feature_extractor = models["feature_extractor"]
        self._processed_signal: SignalData | None = None

        # 连接本域信号
        import_view = main_window.import_view
        import_view.files_added.connect(self.import_files)
        import_view.channel_changed.connect(self._on_channel_selection_changed)

    @property
    def processed_signal(self) -> SignalData | None:
        return self._processed_signal

    @processed_signal.setter
    def processed_signal(self, sig: SignalData | None) -> None:
        self._processed_signal = sig

    def get_active_signal(self) -> SignalData | None:
        """获取当前活跃信号（预处理优先）"""
        if self._processed_signal is not None:
            return self._processed_signal
        sigs = self._analysis_model.signals
        return sigs[0] if sigs else None

    def get_active_channel(self) -> int:
        return self._mw.import_view.get_selected_channel()

    def import_files(self, filepaths: list[str]) -> None:
        for filepath in filepaths:
            try:
                signal_data = SignalData.load_from_file(filepath)
                signal_id = self._analysis_model.add_signal(signal_data)

                if self._channel_model.n_channels == 0:
                    self._channel_model.update_from_signal(
                        signal_data.n_channels, signal_data.channel_names
                    )
                    self._mw.import_view.update_channel_list(signal_data.channel_names)
                    self._mw.import_view.set_channel_combo_enabled(True)

                self._project_model.add_history(
                    "导入文件", {"file": filepath, "signal_id": signal_id}
                )
                self._mw.status_bar.show_message(
                    f"导入成功: {filepath} ({signal_data.n_channels} 通道, {signal_data.n_samples} 点)", 5000
                )
            except Exception as e:
                logger.error(f"导入文件失败: {filepath} - {e}")
                QMessageBox.warning(
                    self._mw, "导入失败", f"无法导入文件:\n{filepath}\n\n错误: {str(e)}"
                )

        if self._analysis_model.signals:
            self._processed_signal = None
            self._mw.toolbar_view.set_buttons_enabled(True)

            first = self._analysis_model.signals[0]
            self._mw.preview_view.set_signal(first, 0)
            self._mw.preview_view.update_info(
                filename=first.metadata.get("source", "signal_1"),
                n_channels=first.n_channels,
                fs=first.fs,
                duration=first.duration,
                window_size=self._feature_extractor._window_size,
                overlap_ratio=self._feature_extractor._overlap_ratio,
            )
            self._mw.analysis_view.update_data_info(
                filename=first.metadata.get("source", "signal_1"),
                n_channels=first.n_channels,
                fs=first.fs,
                duration=first.duration,
                window_size=self._feature_extractor._window_size,
                overlap_ratio=self._feature_extractor._overlap_ratio,
            )
            self._mw.nav_bar.set_current_index(1)

    def _on_channel_selection_changed(self, channel_idx: int) -> None:
        signal = self.get_active_signal()
        if signal:
            self._mw.preview_view.set_signal(signal, channel_idx)
