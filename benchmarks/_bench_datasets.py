"""Picklable datasets for the data-loading benchmark (process workers import them by module path)."""

import numpy as np

from axyvora.data import Dataset


class PythonHeavyDataset(Dataset):
    """Each sample runs a pure-Python loop (like decoding or a Python augmentation) and returns an image."""

    def __init__(self, n: int = 2048, work: int = 3000) -> None:
        self.n, self.work = n, work

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        acc = 0
        for k in range(self.work):  # GIL-bound work
            acc = (acc * 31 + k + i) % 1000003
        return np.full((3, 32, 32), acc % 255, dtype=np.float32) / 255.0, i % 10
