"""GWDataset: thin wrapper around an HDF5 file produced by generate_dataset.py.

HDF5 layout expected:
    /strain   float32  (N, 2, 16384)  — whitened H1+L1 strain
    /params   float64  (N, 9)         — physical BBH parameters
    /splits   int8     (N,)           — 0=train, 1=val, 2=cal

Normalization is applied on-the-fly using stats from BBHPrior.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from gw_fno.data.prior import BBHPrior

__all__ = ["GWDataset", "build_gw_dataloader"]

# split codes stored in /splits dataset
SPLIT_TRAIN = 0
SPLIT_VAL   = 1
SPLIT_CAL   = 2


class GWDataset(Dataset):
    """PyTorch Dataset wrapping a gravitational-wave HDF5 file.

    Args:
        hdf5_path: Path to the HDF5 dataset produced by generate_dataset.py.
        split: One of "train", "val", or "cal".
        prior: A BBHPrior with normalizer stats already loaded (fit or loaded
               from checkpoints/norm_stats.npz). If None, parameters are
               returned in physical units (useful for evaluation scripts).
        device: If provided, tensors are moved to this device in __getitem__.
    """

    def __init__(
        self,
        hdf5_path: str | Path,
        split: str = "train",
        prior: BBHPrior | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()

        split_map = {"train": SPLIT_TRAIN, "val": SPLIT_VAL, "cal": SPLIT_CAL}
        if split not in split_map:
            raise ValueError(f"split must be one of {list(split_map)}, got {split!r}")

        self._path = Path(hdf5_path)
        self._split_code = split_map[split]
        self._prior = prior
        self._device = device

        # Open file to build the index of valid samples for this split
        with h5py.File(self._path, "r") as f:
            splits = f["splits"][:]
            self._indices = np.where(splits == self._split_code)[0]

        if len(self._indices) == 0:
            raise ValueError(f"No samples found for split={split!r} in {self._path}")

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        real_idx = int(self._indices[idx])

        with h5py.File(self._path, "r") as f:
            strain = f["strain"][real_idx]   # (2, 16384) float32
            params = f["params"][real_idx]   # (9,) float64

        strain = torch.from_numpy(strain.astype(np.float32))   # (2, 16384)

        if self._prior is not None:
            params_norm = self._prior.normalize(params[None])[0]   # (9,)
            params_t = torch.from_numpy(params_norm)
        else:
            params_t = torch.from_numpy(params.astype(np.float32))

        if self._device is not None:
            strain = strain.to(self._device)
            params_t = params_t.to(self._device)

        return {"strain": strain, "params": params_t}

    def physical_params(self, idx: int) -> np.ndarray:
        """Return raw physical parameters for sample *idx* (no normalization)."""
        real_idx = int(self._indices[idx])
        with h5py.File(self._path, "r") as f:
            return f["params"][real_idx]


def build_gw_dataloader(
    hdf5_path: str | Path,
    split: str,
    prior: BBHPrior | None,
    batch_size: int = 64,
    shuffle: bool | None = None,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """Convenience wrapper around GWDataset + DataLoader.

    shuffle defaults to True for "train", False for "val" and "cal".
    """
    if shuffle is None:
        shuffle = split == "train"

    ds = GWDataset(hdf5_path, split=split, prior=prior)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(split == "train"),
    )
