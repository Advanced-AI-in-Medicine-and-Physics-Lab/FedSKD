"""Dataset utilities for ASD 3D functional-connectivity volumes.

Each ``.npz`` file is expected to contain four 3D channels:
``degree_weighted``, ``lfcd``, ``reho`` and ``vmhc``, plus a scalar ``label``.
The training pipeline treats the output tensor as channel-first 3D data with shape
``(4, D, H, W)``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from monai.transforms import RandAffined, Resize
from torch.utils.data import Dataset as TorchDataset


DEFAULT_SPATIAL_SIZE = (61, 73, 61)
DEFAULT_CHANNEL_KEYS = ("degree_weighted", "lfcd", "reho", "vmhc")


class ASDDataset(TorchDataset):
    """Load and optionally augment four-channel ASD 3D volumes.

    Args:
        data_list: Iterable of paths to ``.npz`` files.
        spatial_size: Output spatial size. When it differs from the raw data size,
            MONAI ``Resize`` is applied before augmentation.
        data_aug: Whether to apply random left/right flips and affine transforms.
        label_flip: Whether to invert binary labels. Kept for compatibility with
            earlier experiments.
        channel_keys: Keys used to read the four input channels from each ``.npz``.
    """

    def __init__(
        self,
        data_list: Iterable[str],
        spatial_size: Sequence[int] = DEFAULT_SPATIAL_SIZE,
        data_aug: bool = True,
        label_flip: bool = False,
        channel_keys: Sequence[str] = DEFAULT_CHANNEL_KEYS,
    ) -> None:
        self.data_list = list(data_list)
        self.spatial_size = tuple(spatial_size)
        self.data_aug = data_aug
        self.label_flip = label_flip
        self.channel_keys = tuple(channel_keys)

        self.resize = None
        if self.spatial_size != DEFAULT_SPATIAL_SIZE:
            self.resize = Resize(spatial_size=self.spatial_size)

        # RandAffined expects channel-first data. ``keys`` is used because MONAI
        # dictionary transforms keep future extension to labels/masks simple.
        self.transform = RandAffined(
            keys=["volume"],
            mode="bilinear",
            prob=0.5,
            translate_range=(8, 8, 8),
            rotate_range=(np.pi, np.pi, np.pi),
            scale_range=(0.03, 0.03, 0.03),
            padding_mode="border",
        )

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        with np.load(self.data_list[index]) as npz:
            label = np.asarray([npz["label"]], dtype=np.float32)
            volume = np.stack([npz[key] for key in self.channel_keys], axis=0).astype(np.float32)

        volume = self._augment(volume)
        volume = self._normalize(volume)

        if self.label_flip:
            label = 1.0 - label

        return {"input": volume, "label": label}

    @staticmethod
    def _normalize(volume: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Apply per-channel z-score normalization."""
        volume = np.asarray(volume, dtype=np.float32)
        mean = np.mean(volume, axis=(1, 2, 3), keepdims=True)
        std = np.std(volume, axis=(1, 2, 3), keepdims=True)
        return (volume - mean) / (std + eps)

    def _augment(self, volume: np.ndarray) -> np.ndarray:
        """Resize and augment a channel-first 3D volume."""
        if self.resize is not None:
            volume = self.resize(volume)

        if self.data_aug:
            if np.random.rand() < 0.5:
                # Flip along one spatial axis. Axis 0 is the channel dimension.
                random_axis = np.random.randint(1, 4)
                volume = np.flip(volume, axis=random_axis)

            volume = self.transform({"volume": volume})["volume"]

        # ``np.flip`` may create negative strides; DataLoader/Tensor conversion
        # is safer with contiguous arrays.
        return np.ascontiguousarray(volume, dtype=np.float32)


# Backward-compatible alias for existing code that imports ``Dataset``.
Dataset = ASDDataset
