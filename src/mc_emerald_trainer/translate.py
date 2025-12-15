from __future__ import annotations

import functools


class TranslateError(RuntimeError):
    pass


@functools.lru_cache(maxsize=32)
def get_version_translator(*, platform: str, data_version: int):
    """
    获取 PyMCTranslate 的版本翻译器（带缓存）。
    """
    try:
        import logging

        logging.getLogger("PyMCTranslate").setLevel(logging.WARNING)
        import PyMCTranslate
    except Exception as e:  # noqa: BLE001
        raise TranslateError("缺少 PyMCTranslate 依赖，请安装: pip install -e \".[data]\"") from e

    manager = PyMCTranslate.new_translation_manager()
    return manager.get_version(platform, data_version)

