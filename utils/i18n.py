"""国际化（i18n）框架 — P2 预留

当前为占位实现，所有文本使用中文。
P2 阶段可实现完整的语言切换。
"""

from typing import Any

# 翻译字典
_translations: dict[str, dict[str, str]] = {
    "zh_CN": {},
    "en_US": {},
}

_current_lang: str = "zh_CN"


def set_language(lang: str) -> None:
    """设置当前语言

    Args:
        lang: 语言代码，如 'zh_CN', 'en_US'
    """
    global _current_lang
    if lang in _translations:
        _current_lang = lang


def get_language() -> str:
    """获取当前语言代码"""
    return _current_lang


def _(text: str, *args: Any, **kwargs: Any) -> str:
    """翻译函数

    在当前语言字典中查找翻译，若未找到则返回原文。
    支持 str.format() 风格参数。

    Args:
        text: 待翻译文本
        *args: 位置参数
        **kwargs: 关键字参数

    Returns:
        翻译后的文本

    Example:
        >>> _("你好")
        '你好'
        >>> _("共 {count} 个文件", count=5)
        '共 5 个文件'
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
    """添加翻译条目

    Args:
        lang: 语言代码
        source: 源文本
        target: 翻译文本
    """
    if lang not in _translations:
        _translations[lang] = {}
    _translations[lang][source] = target
