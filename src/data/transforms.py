"""Image preprocessing, normalization, and augmentation transforms."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def ensure_rgb_pil(img: Image.Image) -> Image.Image:
    """Convert grayscale, RGBA, or palette PIL images to 3-channel RGB."""
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


class OptionalRobustCorruption:
    """Apply a random robustness perturbation during robust-training ablation.

    Standard training never uses this transform; it is enabled only when
    ``robust_aug=True`` for the robust-training ablation in Experiment 05.
    """

    def __init__(self, robust_cfg: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.robust_cfg = robust_cfg
        self.rng = random.Random(seed)
        self.perturbations = [
            "gaussian_noise",
            "jpeg_compression",
            "gaussian_blur",
            "contrast_brightness",
        ]

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.rng.random() > 0.5:
            return img
        from src.perturbations.shift import apply_perturbation

        ptype = self.rng.choice(self.perturbations)
        severity = self.rng.randint(1, 3)
        sub_seed = self.rng.randint(0, 100_000)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        corrupted = apply_perturbation(
            arr, perturbation=ptype, severity=severity, seed=sub_seed, cfg=self.robust_cfg
        )
        corrupted_u8 = np.clip(corrupted * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(corrupted_u8, mode="RGB")


def build_transforms(
    image_size: int = 224,
    split: str = "train",
    robust_aug: bool = False,
    robust_cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> transforms.Compose:
    """Construct torchvision transform pipelines for train vs val/test splits.

    Args:
        image_size: Target spatial size (default 224).
        split: One of ``"train"``, ``"val"``, ``"test"``.
        robust_aug: If True and ``split == "train"``, enables optional corruption augmentation.
        robust_cfg: Optional parsed ``robustness.yaml`` dictionary.
        seed: Random seed for optional robust augmentation.

    Returns:
        Composed torchvision transform pipeline.
    """
    ops: list[Any] = [
        transforms.Lambda(ensure_rgb_pil),
        transforms.Resize((image_size, image_size)),
    ]
    if split == "train":
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            ]
        )
        if robust_aug:
            ops.append(OptionalRobustCorruption(robust_cfg=robust_cfg, seed=seed))

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def build_tensor_normalize() -> transforms.Normalize:
    """Return the ImageNet normalization transform for [0, 1] tensors."""
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def normalize_numpy_to_tensor(img_float01: np.ndarray) -> torch.Tensor:
    """Convert an HxWx3 float32 image in [0, 1] to a normalized (3, H, W) tensor."""
    tensor = torch.from_numpy(np.ascontiguousarray(img_float01.transpose(2, 0, 1))).float()
    return build_tensor_normalize()(tensor)


def denormalize_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized (C, H, W) or (1, C, H, W) tensor back to float32 [0, 1] HxWx3."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(3, 1, 1)
    unnorm = torch.clamp(tensor * std + mean, 0.0, 1.0)
    return unnorm.detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32)
