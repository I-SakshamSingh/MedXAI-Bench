"""Tests for unified dataset registry, transforms, and MedMNIST integration."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.dataset import MedicalImageDataset
from src.data.registry import build_dataset
from src.data.transforms import build_transforms, denormalize_to_numpy


def test_transforms_grayscale_to_3ch_and_size() -> None:
    gray = Image.fromarray(np.full((64, 64), 128, dtype=np.uint8), mode="L")
    tf = build_transforms(image_size=224, split="test")
    tensor = tf(gray)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)

    recovered = denormalize_to_numpy(tensor)
    assert recovered.shape == (224, 224, 3)
    assert 0.0 <= recovered.min() <= recovered.max() <= 1.0


def test_missing_manual_dataset_raises_helpful_error() -> None:
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        build_dataset("ham10000")


def test_medical_image_dataset_array_mode() -> None:
    imgs = np.random.randint(0, 255, size=(6, 64, 64), dtype=np.uint8)
    labels = [0, 1, 0, 1, 0, 1]
    ds = MedicalImageDataset(
        images=imgs,
        labels=labels,
        class_names=["neg", "pos"],
        transform=build_transforms(image_size=224, split="val"),
    )
    assert len(ds) == 6
    x, y = ds[0]
    assert x.shape == (3, 224, 224)
    assert y in (0, 1)


def test_medmnist_registry_loads_splits() -> None:
    bundle = build_dataset("medmnist", subset="pneumoniamnist")
    assert bundle.num_classes == 2
    assert bundle.train is not None and len(bundle.train) > 0
    assert bundle.val is not None and len(bundle.val) > 0
    assert len(bundle.test) > 0
    x, y = bundle.test[0]
    assert x.shape == (3, 224, 224)
    assert y in (0, 1)
    assert bundle.class_weights.shape == (2,)
