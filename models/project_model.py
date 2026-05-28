"""项目管理数据模型"""

import json
import logging
import os
from datetime import datetime
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

logger = logging.getLogger(__name__)


class ProjectModel(QObject):
    """项目管理模型

    管理项目元信息、会话保存与加载。
    """

    changed = pyqtSignal()
    history_changed = pyqtSignal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._project_name: str = "未命名项目"
        self._created_at: str = datetime.now().isoformat()
        self._history: list[dict[str, Any]] = []
        self._session_dir: str = os.path.expanduser("~/.signal_analyzer/sessions")

    # ---- 属性 ----

    @property
    def project_name(self) -> str:
        """项目名称"""
        return self._project_name

    @project_name.setter
    def project_name(self, value: str) -> None:
        self._project_name = value
        self.changed.emit()

    @property
    def created_at(self) -> str:
        """创建时间"""
        return self._created_at

    @property
    def history(self) -> list[dict]:
        """操作历史"""
        return self._history

    # ---- 方法 ----

    def add_history(self, action: str, details: dict[str, Any] | None = None) -> None:
        """添加操作历史记录

        Args:
            action: 操作描述
            details: 操作详情
        """
        self._history.append({
            "action": action,
            "details": details or {},
            "timestamp": datetime.now().isoformat(),
        })
        self.history_changed.emit()

    def save_session(self, filepath: str, model_data: dict[str, Any]) -> None:
        """保存会话到 JSON 文件

        Args:
            filepath: 会话文件路径
            model_data: 模型数据（可序列化的部分）
        """
        os.makedirs(self._session_dir, exist_ok=True)

        session: dict[str, Any] = {
            "project_name": self._project_name,
            "created_at": self._created_at,
            "saved_at": datetime.now().isoformat(),
            "history": self._history,
            "data": model_data,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(session, f, ensure_ascii=False, indent=2, default=str)

        logger.info(f"会话已保存: {filepath}")

    def load_session(self, filepath: str) -> dict[str, Any] | None:
        """从 JSON 文件加载会话

        Args:
            filepath: 会话文件路径

        Returns:
            加载的数据字典，失败返回 None
        """
        if not os.path.exists(filepath):
            logger.warning(f"会话文件不存在: {filepath}")
            return None

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                session = json.load(f)

            self._project_name = session.get("project_name", "未命名项目")
            self._created_at = session.get("created_at", datetime.now().isoformat())
            self._history = session.get("history", [])
            self.changed.emit()

            logger.info(f"会话已加载: {filepath}")
            return session.get("data", {})

        except Exception as e:
            logger.error(f"加载会话失败: {e}")
            return None
