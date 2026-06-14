"""算法插件加载器

通过 Python entry_points 发现外部安装的算法插件。

外部包在 setup.py / pyproject.toml 中注册：

    [project.entry-points."signal_analyzer.detectors"]
    my_detector = "mypackage.detector:MyDetectorClass"

本模块加载后追加到全局注册表。
"""

import logging
from importlib.metadata import entry_points
from typing import Any

logger = logging.getLogger(__name__)

_LOADED: bool = False


def discover_plugins() -> dict[str, dict[str, Any]]:
    """发现所有通过 entry_points 注册的算法插件

    Returns:
        {"detectors": {"name": cls, ...}, "clusterers": {"name": cls, ...}}
    """
    global _LOADED
    plugins: dict[str, dict[str, Any]] = {"detectors": {}, "clusterers": {}}

    try:
        eps = entry_points()
        for group in ("signal_analyzer.detectors", "signal_analyzer.clusterers"):
            try:
                group_eps = eps.select(group=group)
            except AttributeError:
                try:
                    group_eps = eps.get(group, [])
                except AttributeError:
                    continue

            target = "detectors" if "detector" in group else "clusterers"
            for ep in group_eps:
                try:
                    cls = ep.load()
                    plugins[target][ep.name] = cls
                    logger.debug(f"插件加载: [{group}] {ep.name} → {cls.__name__}")
                except Exception as e:
                    logger.warning(f"插件加载失败: {ep.name} ({e})")

    except Exception as e:
        logger.warning(f"entry_points 发现失败: {e}")

    _LOADED = True
    return plugins


def merge_plugins(plugins: dict, registry: dict, category: str) -> int:
    """将发现的外部插件合并到注册表

    Args:
        plugins: discover_plugins() 返回值
        registry: 目标注册表 (eg. _DETECTOR_REGISTRY)
        category: "detectors" | "clusterers"

    Returns:
        新增插件数
    """
    count = 0
    for name, cls in plugins.get(category, {}).items():
        if name not in registry:
            registry[name] = cls
            count += 1
            logger.info(f"注册外部算法: [{category}] {name} → {cls.__name__}")
    return count
