"""Model factory and checkpoint utilities driven by YAML configs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn

from src.utils.logging import load_yaml, resolve_path

MODEL_CONFIG_MAP: dict[str, str] = {
    "resnet50": "configs/model_resnet50.yaml",
    "densenet121": "configs/model_densenet121.yaml",
    "vit_small": "configs/model_vit_small.yaml",
}

_INDEX_PATTERN = re.compile(r"^([a-zA-Z0-9_]+)\[(-?\d+)\]$")


def load_model_config(name_or_path: str | Path) -> dict[str, Any]:
    """Load a model YAML config by short name or path."""
    key = str(name_or_path).lower()
    if key in MODEL_CONFIG_MAP:
        return load_yaml(MODEL_CONFIG_MAP[key])
    return load_yaml(name_or_path)


def resolve_module_by_path(model: nn.Module, layer_path: str) -> nn.Module:
    """Resolve a submodule via dotted/indexed path (e.g., ``blocks[-1].norm1``)."""
    current: Any = model
    for part in layer_path.split("."):
        match = _INDEX_PATTERN.match(part)
        if match:
            attr_name, idx_str = match.groups()
            current = getattr(current, attr_name)[int(idx_str)]
        else:
            current = getattr(current, part)
    if not isinstance(current, nn.Module):
        raise ValueError(f"Resolved object at '{layer_path}' is not an nn.Module.")
    return current


def create_model(
    name_or_cfg: str | Path | dict[str, Any],
    num_classes: int = 2,
    pretrained: bool | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate a classification model from YAML config via ``timm``.

    Args:
        name_or_cfg: Short model name, path to YAML config, or parsed config dict.
        num_classes: Number of target output classes.
        pretrained: Optional override for ImageNet pretrained weights.

    Returns:
        Tuple of ``(nn.Module, model_config_dict)``.
    """
    cfg = name_or_cfg if isinstance(name_or_cfg, dict) else load_model_config(name_or_cfg)
    use_pretrained = bool(cfg.get("pretrained", True)) if pretrained is None else pretrained
    timm_name = cfg["timm_name"]

    model = timm.create_model(
        timm_name,
        pretrained=use_pretrained,
        num_classes=num_classes,
    )
    return model, cfg


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trained model checkpoint saved by ``src.models.train``."""
    ckpt_path = resolve_path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = payload["model_config"]
    num_classes = int(payload["num_classes"])
    model, _ = create_model(model_cfg, num_classes=num_classes, pretrained=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
