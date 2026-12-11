"""Unit tests for model factory, target layer resolution, and fast training loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.data.dataset import DatasetBundle, MedicalImageDataset
from src.data.transforms import build_transforms
from src.models.factory import create_model, load_checkpoint, resolve_module_by_path
from src.models.train import train_model


def test_model_factory_and_target_layers() -> None:
    for name in ("resnet50", "densenet121", "vit_small"):
        model, cfg = create_model(name, num_classes=2, pretrained=False)
        target = resolve_module_by_path(model, cfg["target_layer"])
        assert isinstance(target, torch.nn.Module)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 2)


def test_train_model_saves_and_reloads_checkpoint(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    tf = build_transforms(image_size=224, split="test")
    imgs_tr = rng.integers(0, 255, size=(12, 64, 64, 3), dtype=np.uint8)
    imgs_ev = rng.integers(0, 255, size=(6, 64, 64, 3), dtype=np.uint8)
    labels_tr = [i % 2 for i in range(12)]
    labels_ev = [i % 2 for i in range(6)]

    bundle = DatasetBundle(
        name="synthetic",
        modality="test",
        class_names=["neg", "pos"],
        num_classes=2,
        train=MedicalImageDataset(imgs_tr, labels_tr, ["neg", "pos"], transform=tf),
        val=MedicalImageDataset(imgs_ev, labels_ev, ["neg", "pos"], transform=tf),
        test=MedicalImageDataset(imgs_ev, labels_ev, ["neg", "pos"], transform=tf),
        class_weights=torch.tensor([1.0, 1.0]),
        metadata={},
    )
    _, cfg = create_model("resnet50", num_classes=2, pretrained=False)
    res = train_model(
        bundle=bundle,
        model_cfg=cfg,
        epochs=1,
        batch_size=4,
        pretrained=False,
        checkpoint_dir=tmp_path,
        seed=42,
    )
    assert res.checkpoint_path.exists()
    loaded_model, payload = load_checkpoint(res.checkpoint_path)
    assert payload["num_classes"] == 2
    assert isinstance(loaded_model, torch.nn.Module)
