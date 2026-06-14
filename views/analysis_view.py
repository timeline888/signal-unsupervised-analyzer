"""分析概览视图——展示当前数据分析状态与快速入口"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QGridLayout, QProgressBar, QSplitter,
)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QFont


class AnalysisView(QWidget):
    """分析概览页面

    展示：
      - 当前数据基本信息
      - 异常检测 / 聚类分析状态
      - 快速跳转到「结果」/「聚类」页的按钮

    各卡片通过垂直 QSplitter 布局，支持上下拖拽调整大小。
    """

    goto_page = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_ui()
        self._clear_state()

    # ------------------------------------------------------------------ #
    # 公开接口（由 AppController 调用）
    # ------------------------------------------------------------------ #

    def update_data_info(self, filename: str, n_channels: int,
                       fs: float, duration: float,
                       window_size: int = 1024, overlap_ratio: float = 0.5) -> None:
        """更新数据基本信息"""
        self._file_label.setText(filename)
        self._ch_label.setText(f"{n_channels} 通道")
        self._fs_label.setText(f"{fs:.0f} Hz")
        self._dur_label.setText(f"{duration:.3f} s")
        self._data_group.show()

        # 更新预处理参数显示
        self.update_preprocessing_params(window_size, overlap_ratio)

    def update_detection_state(self, done: bool, n_anomalies: int = 0,
                              algorithm: str = "") -> None:
        """更新异常检测状态"""
        if done:
            self._det_status_label.setText("已完成")
            self._det_status_label.setStyleSheet("color: #27ae60; font-weight: bold;")
            self._det_detail_label.setText(f"算法：{algorithm}｜异常点：{n_anomalies}")
            self._det_goto_btn.setVisible(True)
        else:
            self._det_status_label.setText("未执行")
            self._det_status_label.setStyleSheet("color: #e67e22;")
            self._det_detail_label.setText("点击顶部工具栏「执行检测」开始")
            self._det_goto_btn.setVisible(False)
        self._det_group.show()

    def update_clustering_state(self, done: bool, n_clusters: int = 0,
                               algorithm: str = "") -> None:
        """更新聚类分析状态"""
        if done:
            self._clu_status_label.setText("已完成")
            self._clu_status_label.setStyleSheet("color: #27ae60; font-weight: bold;")
            self._clu_detail_label.setText(f"算法：{algorithm}｜聚类数：{n_clusters}")
            self._clu_goto_btn.setVisible(True)
        else:
            self._clu_status_label.setText("未执行")
            self._clu_status_label.setStyleSheet("color: #e67e22;")
            self._clu_detail_label.setText("点击顶部工具栏「执行聚类」开始")
            self._clu_goto_btn.setVisible(False)
        self._clu_group.show()

    def update_preprocessing_params(self, window_size: int, overlap_ratio: float) -> None:
        """更新预处理参数显示"""
        self._win_size_label.setText(f"{window_size} 点")
        self._overlap_label.setText(f"{overlap_ratio:.0%}")
        step = int(window_size * (1 - overlap_ratio))
        self._step_label.setText(f"{step} 点")
        self._preproc_group.show()

    def update_feature_contribution(self, contribution: list[dict]) -> None:
        """更新特征贡献度排名"""
        # 清除旧内容
        while self._contrib_layout.count() > 0:
            item = self._contrib_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not contribution:
            self._contrib_group.hide()
            return

        # 显示 Top 10
        top_n = min(10, len(contribution))
        header = QLabel(f"Top {top_n} 特征（方差+ANOVA 综合排名）")
        header.setStyleSheet("color: #888; font-size: 11px;")
        self._contrib_layout.addWidget(header)
        self._contrib_group.setMinimumWidth(360)

        for item in contribution[:top_n]:
            row = QHBoxLayout()
            row.setSpacing(8)

            # 排名徽章
            rank_label = QLabel(f"#{item['rank']}")
            rank_label.setFixedWidth(30)
            rank_label.setStyleSheet("font-weight: bold; color: #333;")

            # 特征名
            name_label = QLabel(item["name"])
            name_label.setStyleSheet("font-weight: bold;")

            # 贡献度进度条
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(int(item["score"] * 100))
            bar.setTextVisible(True)
            bar.setFormat(f"{item['score']:.1%}")
            bar.setFixedHeight(18)
            bar.setMinimumWidth(120)

            row.addWidget(rank_label)
            row.addWidget(name_label)
            row.addWidget(bar, 1)
            self._contrib_layout.addLayout(row)

        self._contrib_group.show()

    def clear_all(self) -> None:
        """清空所有状态（数据卸载时调用）"""
        self._clear_state()

    # ------------------------------------------------------------------ #
    # 内部方法
    # ------------------------------------------------------------------ #

    def _clear_state(self) -> None:
        self._data_group.hide()
        self._preproc_group.hide()
        self._contrib_group.hide()
        self._det_group.hide()
        self._clu_group.hide()

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(20)

        # 标题
        title = QLabel("分析概览")
        title.setFont(QFont("Microsoft YaHei", 16, QFont.Weight.Bold))
        root.addWidget(title)

        # ---- 可拖拽的垂直分割器（所有卡片） ----
        self._splitter = QSplitter(Qt.Orientation.Vertical)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setHandleWidth(6)
        self._splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #d0d0d0;
                border-radius: 2px;
            }
            QSplitter::handle:hover {
                background-color: #3498db;
            }
            QSplitter::handle:pressed {
                background-color: #2980b9;
            }
        """)

        # ---- 数据信息卡片 ----
        self._data_group = self._make_card("数据信息")
        data_grid = QGridLayout()
        data_grid.setContentsMargins(12, 8, 12, 12)
        data_grid.setSpacing(8)

        self._file_label = QLabel("-")
        self._ch_label = QLabel("-")
        self._fs_label = QLabel("-")
        self._dur_label = QLabel("-")

        data_grid.addWidget(self._label_bold("文件："), 0, 0)
        data_grid.addWidget(self._file_label, 0, 1)
        data_grid.addWidget(self._label_bold("通道："), 0, 2)
        data_grid.addWidget(self._ch_label, 0, 3)
        data_grid.addWidget(self._label_bold("采样率："), 1, 0)
        data_grid.addWidget(self._fs_label, 1, 1)
        data_grid.addWidget(self._label_bold("时长："), 1, 2)
        data_grid.addWidget(self._dur_label, 1, 3)
        data_grid.setColumnStretch(4, 1)

        self._data_group.layout().addLayout(data_grid)
        self._splitter.addWidget(self._data_group)

        # ---- 预处理参数卡片 ----
        self._preproc_group = self._make_card("预处理参数")
        preproc_grid = QGridLayout()
        preproc_grid.setContentsMargins(12, 8, 12, 12)
        preproc_grid.setSpacing(8)

        self._win_size_label = QLabel("-")
        self._overlap_label = QLabel("-")
        self._step_label = QLabel("-")

        preproc_grid.addWidget(self._label_bold("窗口大小："), 0, 0)
        preproc_grid.addWidget(self._win_size_label, 0, 1)
        preproc_grid.addWidget(self._label_bold("重叠率："), 0, 2)
        preproc_grid.addWidget(self._overlap_label, 0, 3)
        preproc_grid.addWidget(self._label_bold("滑动步长："), 1, 0)
        preproc_grid.addWidget(self._step_label, 1, 1)
        preproc_grid.setColumnStretch(4, 1)

        self._preproc_group.layout().addLayout(preproc_grid)
        self._splitter.addWidget(self._preproc_group)

        # ---- 特征贡献度排名 ----
        self._contrib_group = self._make_card("特征贡献度排名")
        self._contrib_layout = QVBoxLayout()
        self._contrib_layout.setContentsMargins(12, 4, 12, 8)
        self._contrib_layout.setSpacing(4)
        self._contrib_group.layout().addLayout(self._contrib_layout)
        self._splitter.addWidget(self._contrib_group)

        # ---- 异常检测状态 ----
        self._det_group, self._det_status_label, self._det_detail_label, \
            self._det_goto_btn = self._make_task_card(
                "异常检测", "去查看结果", 3,
            )
        self._splitter.addWidget(self._det_group)

        # ---- 聚类分析状态 ----
        self._clu_group, self._clu_status_label, self._clu_detail_label, \
            self._clu_goto_btn = self._make_task_card(
                "聚类分析", "去查看聚类", 4,
            )
        self._splitter.addWidget(self._clu_group)

        # 设置初始分割比例（5个卡片合理分配）
        self._splitter.setSizes([130, 110, 260, 130, 130])

        root.addWidget(self._splitter, 1)  # stretch factor 1

        # 使用提示
        tip = QLabel("\U0001f4a1 提示：使用顶部工具栏选择算法参数，然后点击「执行检测」或「执行聚类」。"
                     "\n       拖动卡片之间的分隔条可调整各区域高度。")
        tip.setStyleSheet("color: #888; font-size: 12px;")
        tip.setWordWrap(True)
        root.addWidget(tip)

    # ------------------------------------------------------------------ #

    @staticmethod
    def _label_bold(text: str) -> QLabel:
        lb = QLabel(text)
        lb.setStyleSheet("font-weight: bold; color: #555;")
        return lb

    @staticmethod
    def _make_card(title: str) -> QFrame:
        card = QFrame()
        card.setObjectName("stat_card")
        card.setStyleSheet("""
            QFrame#stat_card {
                background-color: white;
                border: 1px solid #e0e0e0;
                border-radius: 8px;
                padding: 8px;
            }
        """)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        tt = QLabel(title)
        tt.setStyleSheet("font-weight: bold; font-size: 14px; color: #333;")
        lay.addWidget(tt)
        return card

    def _make_task_card(self, title: str, btn_text: str,
                        target_page: int) -> tuple:
        card = self._make_card(title)
        h = QHBoxLayout()
        h.setContentsMargins(12, 4, 12, 8)
        h.setSpacing(12)

        status_label = QLabel("未执行")
        status_label.setStyleSheet("color: #e67e22;")

        detail_label = QLabel("-")
        detail_label.setStyleSheet("color: #666; font-size: 12px;")

        goto_btn = QPushButton(btn_text)
        goto_btn.setVisible(False)
        goto_btn.setFixedWidth(100)
        goto_btn.clicked.connect(lambda: self.goto_page.emit(target_page))

        h.addWidget(status_label)
        h.addSpacing(16)
        h.addWidget(detail_label)
        h.addStretch()
        h.addWidget(goto_btn)

        card.layout().addLayout(h)
        return card, status_label, detail_label, goto_btn
