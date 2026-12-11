"""Unified PyTorch Dataset class for medical imaging benchmarks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import ensure_rgb_pil


class MedicalImageDataset(Dataset):
    """Unified Dataset supporting file-path CSV splits and in-memory image arrays.

    Returns ``(image_tensor, label_int)`` pairs while preserving metadata and
    class names on the dataset instance.
    """

    def __init__(
        self,
        images: list[str | Path] | np.ndarray,
        labels: list[int] | np.ndarray,
        class_names: list[str],
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        metadata_df: pd.DataFrame | None = None,
    ) -> None:
        if len(images) != len(labels):
            raise ValueError(f"Mismatched lengths: {len(images)} images vs {len(labels)} labels.")
        self.images = images
        self.labels = [int(y) for y in labels]
        self.class_names = class_names
        self.transform = transform
        self.metadata_df = metadata_df
        self._is_array = isinstance(images, np.ndarray)

    def __len__(self) -> int:
        return len(self.labels)

    def load_pil_image(self, idx: int) -> Image.Image:
        """Load the raw RGB PIL image at ``idx`` before transforms."""
        if self._is_array:
            arr = self.images[idx]
            if arr.ndim == 2:
                pil_img = Image.fromarray(arr.astype(np.uint8), mode="L")
            elif arr.ndim == 3 and arr.shape[2] == 1:
                pil_img = Image.fromarray(arr[:, :, 0].astype(np.uint8), mode="L")
            else:
                pil_img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
            return ensure_rgb_pil(pil_img)

        img_path = Path(self.images[idx])
        if not img_path.exists():
            raise FileNotFoundError(f"Image file not found: {img_path}")
        with Image.open(img_path) as im:
            return ensure_rgb_pil(im.copy())

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        pil_img = self.load_pil_image(idx)
        if self.transform is not None:
            tensor = self.transform(pil_img)
        else:
            arr = np.asarray(pil_img, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        return tensor, self.labels[idx]


@dataclass
class DatasetBundle:
    """Container holding train/val/test datasets, class metadata, and class weights."""

    name: str
    modality: str
    class_names: list[str]
    num_classes: int
    train: MedicalImageDataset | None
    val: MedicalImageDataset | None
    test: MedicalImageDataset
    class_weights: torch.Tensor
    metadata: dict[str, Any]


def compute_class_weights(labels: list[int] | np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights for CrossEntropyLoss."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(
        np.float32
    )
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)
