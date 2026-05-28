"""算法参数动态面板"""

from typing import Any

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QLineEdit, QSpinBox,
    QDoubleSpinBox, QComboBox, QGroupBox, QLabel, QScrollArea,
    QPushButton, QHBoxLayout,
)
from PyQt6.QtCore import pyqtSignal


class ParamPanel(QWidget):
    """算法参数动态配置面板

    根据所选算法类型和名称动态生成参数控件。

    信号:
        params_changed(dict): 参数变更时发射
    """

    params_changed = pyqtSignal(dict)
    apply_requested = pyqtSignal(dict)

    # 算法参数定义
    _ALGORITHM_PARAMS: dict[str, dict[str, dict[str, Any]]] = {
        "detector": {
            "isolation_forest": {
                "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 1000, "label": "树的数量"},
                "contamination": {"type": "float", "default": 0.1, "min": 0.01, "max": 0.5, "step": 0.01, "label": "异常比例"},
                "max_samples": {"type": "float", "default": 1.0, "min": 0.1, "max": 1.0, "step": 0.1, "label": "采样比例"},
            },
            "one_class_svm": {
                "nu": {"type": "float", "default": 0.05, "min": 0.01, "max": 0.5, "step": 0.01, "label": "nu 参数"},
                "gamma": {"type": "combo", "default": "scale", "options": ["scale", "auto"], "label": "gamma"},
                "kernel": {"type": "combo", "default": "rbf", "options": ["rbf", "linear", "poly", "sigmoid"], "label": "核函数"},
            },
            "autoencoder": {
                "epochs": {"type": "int", "default": 100, "min": 10, "max": 1000, "label": "训练轮数"},
                "batch_size": {"type": "int", "default": 32, "min": 8, "max": 512, "label": "批大小"},
                "learning_rate": {"type": "float", "default": 0.001, "min": 0.0001, "max": 0.1, "step": 0.0001, "decimals": 4, "label": "学习率"},
                "threshold_percentile": {"type": "int", "default": 95, "min": 50, "max": 100, "label": "阈值分位数(%)"},
            },
            "lof": {
                "n_neighbors": {"type": "int", "default": 20, "min": 2, "max": 200, "label": "近邻数"},
                "contamination": {"type": "float", "default": 0.1, "min": 0.01, "max": 0.5, "step": 0.01, "label": "异常比例"},
                "metric": {"type": "combo", "default": "minkowski", "options": ["minkowski", "euclidean", "manhattan", "cosine"], "label": "距离度量"},
            },
            "elliptic_envelope": {
                "contamination": {"type": "float", "default": 0.1, "min": 0.01, "max": 0.5, "step": 0.01, "label": "异常比例"},
                "support_fraction": {"type": "float", "default": 1.0, "min": 0.5, "max": 1.0, "step": 0.05, "label": "支持比例"},
            },
        },
        "clusterer": {
            "kmeans": {
                "n_clusters": {"type": "int", "default": 3, "min": 1, "max": 20, "label": "聚类数"},
                "max_iter": {"type": "int", "default": 300, "min": 10, "max": 2000, "label": "最大迭代"},
                "n_init": {"type": "int", "default": 10, "min": 1, "max": 100, "label": "初始化次数"},
            },
            "dbscan": {
                "eps": {"type": "float", "default": 0.5, "min": 0.01, "max": 10.0, "step": 0.01, "decimals": 3, "label": "邻域半径 (eps)"},
                "min_samples": {"type": "int", "default": 5, "min": 2, "max": 100, "label": "最小样本数"},
            },
            "gmm": {
                "n_components": {"type": "int", "default": 3, "min": 1, "max": 20, "label": "高斯分量数"},
                "covariance_type": {"type": "combo", "default": "full", "options": ["full", "tied", "diag", "spherical"], "label": "协方差类型"},
                "max_iter": {"type": "int", "default": 100, "min": 10, "max": 1000, "label": "最大迭代"},
                "n_init": {"type": "int", "default": 5, "min": 1, "max": 50, "label": "重启次数"},
            },
        },
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._param_widgets: dict[str, QWidget] = {}
        self._alg_type: str = "detector"
        self._alg_name: str = "isolation_forest"

        self._setup_ui()

    def _setup_ui(self) -> None:
        """构建 UI"""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 滚动区域
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(220)

        container = QWidget()
        self._layout = QVBoxLayout(container)
        self._layout.setContentsMargins(8, 8, 8, 8)
        self._layout.setSpacing(8)

        # 参数分组
        self._param_group = QGroupBox("算法参数")
        self._form_layout = QFormLayout(self._param_group)
        self._form_layout.setSpacing(6)
        self._form_layout.setContentsMargins(8, 16, 8, 8)
        self._layout.addWidget(self._param_group)

        # 应用按钮
        btn_layout = QHBoxLayout()
        self._btn_apply = QPushButton("应用参数")
        self._btn_apply.clicked.connect(self._on_apply)
        btn_layout.addStretch()
        btn_layout.addWidget(self._btn_apply)
        self._layout.addLayout(btn_layout)

        self._layout.addStretch()

        scroll.setWidget(container)
        main_layout.addWidget(scroll)

        # 默认构建 Isolation Forest 参数
        self.build_for_algorithm("detector", "isolation_forest")

    def build_for_algorithm(self, alg_type: str, alg_name: str) -> None:
        """为指定算法构建参数控件

        Args:
            alg_type: 算法类型 ('detector' | 'clusterer')
            alg_name: 算法名称
        """
        self._alg_type = alg_type
        self._alg_name = alg_name

        # 清除旧控件
        while self._form_layout.rowCount() > 0:
            self._form_layout.removeRow(0)
        self._param_widgets.clear()

        # 获取参数定义
        params_def = (
            self._ALGORITHM_PARAMS.get(alg_type, {}).get(alg_name, {})
        )
        if not params_def:
            no_param_label = QLabel("无可用参数")
            self._form_layout.addRow(no_param_label)
            return

        for key, spec in params_def.items():
            widget = self._create_widget(key, spec)
            if widget is not None:
                label = QLabel(spec.get("label", key))
                self._form_layout.addRow(label, widget)
                self._param_widgets[key] = widget

    def _create_widget(self, key: str, spec: dict) -> QWidget | None:
        """根据参数规格创建控件

        Args:
            key: 参数名
            spec: 参数规格字典

        Returns:
            创建的控件
        """
        param_type = spec.get("type", "string")
        default = spec.get("default")

        if param_type == "int":
            widget = QSpinBox()
            widget.setMinimum(spec.get("min", 0))
            widget.setMaximum(spec.get("max", 99999))
            widget.setValue(int(default))
            widget.valueChanged.connect(lambda v: self._on_param_changed(key, v))
            return widget

        elif param_type == "float":
            widget = QDoubleSpinBox()
            widget.setMinimum(spec.get("min", 0.0))
            widget.setMaximum(spec.get("max", 1.0))
            widget.setSingleStep(spec.get("step", 0.01))
            widget.setDecimals(spec.get("decimals", 2))
            widget.setValue(float(default))
            widget.valueChanged.connect(lambda v: self._on_param_changed(key, v))
            return widget

        elif param_type == "combo":
            widget = QComboBox()
            options = spec.get("options", [])
            widget.addItems([str(o) for o in options])
            default_str = str(default)
            if default_str in options:
                widget.setCurrentText(default_str)
            widget.currentTextChanged.connect(lambda v: self._on_param_changed(key, v))
            return widget

        elif param_type == "string":
            widget = QLineEdit()
            widget.setText(str(default))
            widget.textChanged.connect(lambda v: self._on_param_changed(key, v))
            return widget

        return None

    def _on_param_changed(self, key: str, value: Any) -> None:
        """参数变更处理"""
        params = self.get_current_params()
        self.params_changed.emit(params)

    def _on_apply(self) -> None:
        """应用按钮点击"""
        self.apply_requested.emit(self.get_current_params())

    def get_current_params(self) -> dict[str, Any]:
        """获取当前参数值

        Returns:
            参数字典
        """
        params: dict[str, Any] = {}
        params_def = (
            self._ALGORITHM_PARAMS.get(self._alg_type, {}).get(self._alg_name, {})
        )

        for key, widget in self._param_widgets.items():
            spec = params_def.get(key, {})
            param_type = spec.get("type", "string")

            if param_type == "int":
                params[key] = widget.value()
            elif param_type == "float":
                params[key] = widget.value()
            elif param_type == "combo":
                params[key] = widget.currentText()
            elif param_type == "string":
                params[key] = widget.text()

        return params

    def set_params(self, params: dict[str, Any]) -> None:
        """设置参数值

        Args:
            params: 参数键值对
        """
        for key, value in params.items():
            if key in self._param_widgets:
                widget = self._param_widgets[key]
                if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                    widget.setValue(value)
                elif isinstance(widget, QComboBox):
                    widget.setCurrentText(str(value))
                elif isinstance(widget, QLineEdit):
                    widget.setText(str(value))
