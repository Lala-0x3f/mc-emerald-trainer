from __future__ import annotations

from typing import Any


def run_train(*args: Any, **kwargs: Any):
    """
    训练入口的懒加载包装。

    说明：训练依赖 `lightning` 属于可选依赖（`.[train]`），因此 `mc_emerald_trainer.train.*`
    应尽量避免在 import 阶段就强依赖 lightning，便于仅做数据集/工具链使用。
    """

    from .run import run_train as _run_train

    return _run_train(*args, **kwargs)


__all__ = ["run_train"]
