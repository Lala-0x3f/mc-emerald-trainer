"""
dataset 子包导出。

注意：部分模块（例如 `builder`）依赖 `h5py` 等运行时依赖。
为了让用户在“未安装完整 data 依赖”的情况下仍能导入其它轻量子模块（例如 rotation_augment），
这里对导入做了容错。
"""

try:
    from .builder import BuildOptions, build_hdf5_dataset

    __all__ = ["BuildOptions", "build_hdf5_dataset"]
except ModuleNotFoundError as e:
    # 允许仅使用不依赖 h5py 的子模块；真正调用 build_hdf5_dataset 时仍需要安装依赖。
    if e.name != "h5py":
        raise
    __all__ = []
