"""Inference, explanation, perturbation comparison, and results loading service."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from src.data.registry import DATASET_CONFIG_MAP, load_dataset_config
from src.data.transforms import build_transforms, denormalize_to_numpy, ensure_rgb_pil
from src.explainers.baselines import create_explainer, render_heatmap_overlay
from src.metrics.consistency import compute_consistency_metrics
from src.models.factory import MODEL_CONFIG_MAP, load_checkpoint, load_model_config
from src.perturbations.shift import apply_perturbation_to_tensor, list_perturbations
from src.utils.logging import get_logger, load_yaml, resolve_path
from src.utils.seed import get_device

logger = get_logger("app.service")

ALLOWED_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/tiff",
    "image/webp",
}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def encode_rgb_to_base64_png(rgb_u8: np.ndarray) -> str:
    """Encode an HxWx3 uint8 RGB numpy array as a base64 PNG data URL."""
    img = Image.fromarray(rgb_u8.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@dataclass
class LoadedModelEntry:
    """Cached model instance and metadata loaded from a trained checkpoint."""

    dataset: str
    model_name: str
    model: nn.Module
    model_cfg: dict[str, Any]
    class_names: list[str]
    num_classes: int
    checkpoint_path: Path
    is_verification_only: bool


class MedXAIService:
    """Stateful service managing loaded checkpoints, inference, XAI, and experiment results."""

    def __init__(
        self,
        robust_cfg_path: str | Path = "configs/robustness.yaml",
        device_name: str | None = None,
    ) -> None:
        self.robust_cfg = load_yaml(robust_cfg_path)
        self.device = get_device(device_name)
        self.checkpoints_dir = resolve_path(self.robust_cfg["paths"]["checkpoints_dir"])
        self.metrics_dir = resolve_path(self.robust_cfg["paths"]["metrics_dir"])
        self.eval_transform = build_transforms(image_size=224, split="test")
        self.models: dict[tuple[str, str], LoadedModelEntry] = {}

    def load_all_checkpoints(self) -> list[str]:
        """Load all available standard checkpoints from ``checkpoints_dir`` at startup."""
        self.models.clear()
        loaded_keys: list[str] = []
        if not self.checkpoints_dir.exists():
            logger.warning("Checkpoints directory does not exist: %s", self.checkpoints_dir)
            return loaded_keys

        for ds_name in DATASET_CONFIG_MAP:
            if ds_name == "medmnist":
                continue
            for model_name in MODEL_CONFIG_MAP:
                ckpt_path = self.checkpoints_dir / f"{ds_name}_{model_name}.pt"
                if not ckpt_path.exists():
                    continue
                try:
                    model, payload = load_checkpoint(ckpt_path, device=self.device)
                    class_names = [
                        str(c)
                        for c in payload.get(
                            "class_names",
                            [f"class_{i}" for i in range(int(payload["num_classes"]))],
                        )
                    ]
                    entry = LoadedModelEntry(
                        dataset=ds_name,
                        model_name=model_name,
                        model=model,
                        model_cfg=payload["model_config"],
                        class_names=class_names,
                        num_classes=int(payload["num_classes"]),
                        checkpoint_path=ckpt_path,
                        is_verification_only=("mnist" in ds_name.lower()),
                    )
                    self.models[(ds_name, model_name)] = entry
                    loaded_keys.append(f"{ds_name}/{model_name}")
                except Exception as exc:
                    logger.warning("Failed to load checkpoint %s: %s", ckpt_path, exc)

        logger.info("Loaded %d model checkpoints on %s.", len(loaded_keys), self.device)
        return loaded_keys

    def get_entry(self, dataset: str, model: str) -> LoadedModelEntry:
        """Fetch a loaded model entry, attempting a lazy load if present on disk."""
        key = (dataset.lower(), model.lower())
        if key in self.models:
            return self.models[key]

        ckpt_path = self.checkpoints_dir / f"{key[0]}_{key[1]}.pt"
        if ckpt_path.exists():
            self.load_all_checkpoints()
            if key in self.models:
                return self.models[key]

        available = [f"{d}/{m}" for d, m in sorted(self.models.keys())]
        raise FileNotFoundError(
            f"No trained checkpoint found for dataset='{dataset}', model='{model}'. "
            f"Available checkpoints: {available}. "
            "Run `python experiments/01_train_baselines.py --fast` to train demo checkpoints."
        )

    def validate_and_decode_image(
        self,
        raw_bytes: bytes,
        content_type: str | None = None,
    ) -> Image.Image:
        """Validate upload size, MIME type, and decode image bytes to RGB PIL."""
        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
            )
        if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
            # Allow generic octet-stream only if PIL can decode it as a valid image
            if content_type.lower() != "application/octet-stream":
                raise ValueError(
                    f"Unsupported file type '{content_type}'. Allowed: PNG, JPEG, BMP, TIFF, WebP."
                )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                return ensure_rgb_pil(img.copy())
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Uploaded file is not a valid image.") from exc

    def preprocess_pil(self, pil_img: Image.Image) -> torch.Tensor:
        """Preprocess a PIL RGB image to a normalized ``(3, 224, 224)`` tensor."""
        return self.eval_transform(pil_img)

    @torch.no_grad()
    def predict_tensor(
        self,
        entry: LoadedModelEntry,
        tensor: torch.Tensor,
    ) -> dict[str, Any]:
        """Run forward inference on a single preprocessed tensor."""
        x = tensor.unsqueeze(0).to(self.device)
        logits = entry.model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        prob_items = [
            {
                "class_name": entry.class_names[i] if i < len(entry.class_names) else f"class_{i}",
                "probability": float(probs[i]),
            }
            for i in range(len(probs))
        ]
        return {
            "dataset": entry.dataset,
            "model": entry.model_name,
            "predicted_class": prob_items[pred_idx]["class_name"],
            "predicted_index": pred_idx,
            "confidence": float(probs[pred_idx]),
            "probabilities": prob_items,
            "is_verification_only": entry.is_verification_only,
        }

    def explain_tensor(
        self,
        entry: LoadedModelEntry,
        tensor: torch.Tensor,
        explainer_name: str,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Compute saliency map and uint8 heatmap overlay for a tensor."""
        bg_data = torch.stack([torch.zeros_like(tensor), tensor.detach().clone()])
        explainer = create_explainer(
            name=explainer_name,
            model=entry.model,
            model_cfg=entry.model_cfg,
            background_data=bg_data,
            robust_cfg=self.robust_cfg,
            fast=True,
            seed=int(self.robust_cfg.get("seed", 42)),
        )
        if target_class is None:
            pred = self.predict_tensor(entry, tensor)
            target_idx = int(pred["predicted_index"])
        else:
            target_idx = int(target_class)

        saliency = explainer.explain(tensor, target_class=target_idx)
        img_float01 = denormalize_to_numpy(tensor)
        overlay_u8 = render_heatmap_overlay(img_float01, saliency)
        return saliency, overlay_u8, target_idx

    def perturb_and_compare(
        self,
        entry: LoadedModelEntry,
        clean_tensor: torch.Tensor,
        explainer_name: str,
        perturbation: str,
        severity: int,
    ) -> dict[str, Any]:
        """Run clean vs. perturbed prediction, explanation, and consistency metrics."""
        seed = int(self.robust_cfg.get("seed", 42))
        top_k = float(self.robust_cfg.get("metrics", {}).get("default_top_k", 0.10))

        clean_pred = self.predict_tensor(entry, clean_tensor)
        target_idx = int(clean_pred["predicted_index"])

        pert_tensor = apply_perturbation_to_tensor(
            clean_tensor,
            perturbation=perturbation,
            severity=severity,
            seed=seed,
            cfg=self.robust_cfg,
        )
        pert_pred = self.predict_tensor(entry, pert_tensor)

        clean_sal, clean_overlay, _ = self.explain_tensor(
            entry, clean_tensor, explainer_name=explainer_name, target_class=target_idx
        )
        pert_sal, pert_overlay, _ = self.explain_tensor(
            entry, pert_tensor, explainer_name=explainer_name, target_class=target_idx
        )

        consistency = compute_consistency_metrics(clean_sal, pert_sal, top_k=top_k)

        clean_rgb_u8 = np.clip(denormalize_to_numpy(clean_tensor) * 255.0, 0, 255).astype(np.uint8)
        pert_rgb_u8 = np.clip(denormalize_to_numpy(pert_tensor) * 255.0, 0, 255).astype(np.uint8)

        pert_prob_for_clean_cls = float(pert_pred["probabilities"][target_idx]["probability"])
        conf_change = pert_prob_for_clean_cls - float(clean_pred["confidence"])

        return {
            "dataset": entry.dataset,
            "model": entry.model_name,
            "explainer": explainer_name,
            "perturbation": perturbation,
            "severity": int(severity),
            "clean_prediction": clean_pred,
            "perturbed_prediction": pert_pred,
            "clean_image_b64": encode_rgb_to_base64_png(clean_rgb_u8),
            "perturbed_image_b64": encode_rgb_to_base64_png(pert_rgb_u8),
            "clean_heatmap_b64": encode_rgb_to_base64_png(clean_overlay),
            "perturbed_heatmap_b64": encode_rgb_to_base64_png(pert_overlay),
            "consistency": {
                "ssim": float(consistency["ssim"]),
                "spearman": float(consistency["spearman"]),
                "topk_iou": float(consistency["topk_iou"]),
                "cosine": float(consistency["cosine"]),
                "pred_flipped": bool(clean_pred["predicted_index"] != pert_pred["predicted_index"]),
                "confidence_change": float(conf_change),
            },
        }

    def list_datasets_metadata(self) -> list[dict[str, Any]]:
        """List all configured datasets and which models have checkpoints for each."""
        med_cfg = load_dataset_config("medmnist")
        items: list[dict[str, Any]] = []

        for ds_name in ["dermamnist", "pneumoniamnist", "retinamnist", "ham10000", "nih", "aptos"]:
            if ds_name in med_cfg.get("subsets", {}):
                sub = med_cfg["subsets"][ds_name]
                display_name = f"MedMNIST: {ds_name}"
                modality = sub.get("modality", "multi")
                is_verif = True
            else:
                cfg = load_dataset_config(ds_name)
                display_name = cfg.get("display_name", ds_name)
                modality = cfg.get("modality", "unknown")
                is_verif = False

            avail_models = sorted(m for (d, m) in self.models if d == ds_name)
            items.append(
                {
                    "name": ds_name,
                    "display_name": display_name,
                    "modality": modality,
                    "is_verification_only": is_verif,
                    "available_models": avail_models,
                }
            )
        return items

    def list_models_metadata(self) -> list[dict[str, Any]]:
        """List all configured model architectures and available datasets."""
        items: list[dict[str, Any]] = []
        for model_name in MODEL_CONFIG_MAP:
            cfg = load_model_config(model_name)
            avail_ds = sorted(d for (d, m) in self.models if m == model_name)
            items.append(
                {
                    "name": model_name,
                    "display_name": cfg.get("display_name", model_name),
                    "target_layer": cfg.get("target_layer", ""),
                    "available_datasets": avail_ds,
                }
            )
        return items

    def list_perturbations_metadata(self) -> list[dict[str, Any]]:
        """List all configured perturbations and severity levels."""
        severities = [int(s) for s in self.robust_cfg.get("severities", [1, 2, 3, 4, 5])]
        pert_cfgs = self.robust_cfg.get("perturbations", {})
        return [
            {
                "name": pname,
                "description": pert_cfgs.get(pname, {}).get("description", pname),
                "severities": severities,
            }
            for pname in list_perturbations()
        ]

    def load_precomputed_results(self) -> dict[str, list[dict[str, Any]]]:
        """Load precomputed JSON/CSV experiment outputs for the Results dashboard."""

        def _load_json_or_csv(stem: str) -> list[dict[str, Any]]:
            json_path = self.metrics_dir / f"{stem}.json"
            if json_path.exists():
                data = json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            csv_path = self.metrics_dir / f"{stem}.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path).replace({np.nan: None})
                return df.to_dict(orient="records")
            return []

        return {
            "baseline_training": _load_json_or_csv("01_baseline_training"),
            "perturbation_eval": _load_json_or_csv("02_eval_under_perturbation"),
            "explanation_consistency": _load_json_or_csv("03_explanation_consistency"),
            "faithfulness": _load_json_or_csv("04_faithfulness_tests"),
            "ablations": _load_json_or_csv("05_ablations"),
        }
