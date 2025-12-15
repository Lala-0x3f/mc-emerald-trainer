from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Hdf5Split:
    file_path: Path
    split: str
    dataset_name: str


class Hdf5StructuresDataset(Dataset):
    """
    读取 mc-finetune-studio 产出的 HDF5：

    - /train/<dataset_name>/structures
    - /validation/<dataset_name>/structures
    - /test/<dataset_name>/structures
    """

    def __init__(self, spec: Hdf5Split):
        self._spec = spec
        self._h5: h5py.File | None = None
        self._len = self._read_len()

    def _read_len(self) -> int:
        with h5py.File(self._spec.file_path, "r") as h5:
            return int(h5[self._spec.split][self._spec.dataset_name]["structures"].shape[0])

    def __len__(self) -> int:
        return self._len

    def _ensure_open(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self._spec.file_path, "r")
        return self._h5

    def __getitem__(self, idx: int) -> torch.Tensor:
        h5 = self._ensure_open()
        arr = h5[self._spec.split][self._spec.dataset_name]["structures"][idx][()]
        return torch.from_numpy(np.asarray(arr, dtype=np.int64))

