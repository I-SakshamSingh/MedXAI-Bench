"""Config-driven dataset registry and builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset import DatasetBundle, MedicalImageDataset, compute_class_weights
from src.data.transforms import build_transforms
from src.utils.logging import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)

DATASET_CONFIG_MAP: dict[str, str] = {
    "ham10000": "configs/dataset_ham10000.yaml",
    "nih": "configs/dataset_nih.yaml",
    "aptos": "configs/dataset_aptos.yaml",
    "medmnist": "configs/dataset_medmnist.yaml",
    "dermamnist": "configs/dataset_medmnist.yaml",
    "pneumoniamnist": "configs/dataset_medmnist.yaml",
    "retinamnist": "configs/dataset_medmnist.yaml",
}


def load_dataset_config(name_or_path: str | Path) -> dict[str, Any]:
    """Load dataset YAML config by short name or file path."""
    key = str(name_or_path).lower()
    if key in DATASET_CONFIG_MAP:
        return load_yaml(DATASET_CONFIG_MAP[key])
    return load_yaml(name_or_path)


def _binarize_medmnist_labels(labels: np.ndarray, subset_cfg: dict[str, Any]) -> np.ndarray:
    flat = labels.reshape(-1).astype(int)
    task = subset_cfg.get("task", "binary")
    if task == "multiclass":
        return flat
    if "referable_threshold" in subset_cfg:
        thresh = int(subset_cfg["referable_threshold"])
        return (flat >= thresh).astype(int)
    pos = int(subset_cfg.get("positive_class", 1))
    return (flat == pos).astype(int)


def _build_medmnist_bundle(
    cfg: dict[str, Any],
    subset: str = "dermamnist",
    robust_aug: bool = False,
    robust_cfg: dict[str, Any] | None = None,
) -> DatasetBundle:
    import medmnist
    from medmnist import INFO

    subset_key = subset.lower()
    subsets = cfg.get("subsets", {})
    if subset_key not in subsets:
        raise ValueError(f"Unknown MedMNIST subset '{subset}'. Available: {list(subsets.keys())}")
    sub_cfg = subsets[subset_key]
    flag = sub_cfg["medmnist_flag"]
    info = INFO[flag]
    data_cls = getattr(medmnist, info["python_class"])

    root_dir = resolve_path(cfg["data_dir"])
    root_dir.mkdir(parents=True, exist_ok=True)
    download_size = int(cfg.get("download_size", 64))
    image_size = int(cfg.get("image_size", 224))
    seed = int(cfg.get("seed", 42))

    task = sub_cfg.get("task", "binary")
    class_names = (
        sub_cfg["class_names_binary"] if task == "binary" else sub_cfg["class_names_multiclass"]
    )
    num_classes = len(class_names)

    split_datasets: dict[str, MedicalImageDataset] = {}
    for split_name in ("train", "val", "test"):
        raw_ds = data_cls(
            split=split_name,
            download=True,
            size=download_size,
            root=str(root_dir),
        )
        imgs = raw_ds.imgs  # numpy uint8 array (N, H, W) or (N, H, W, 3)
        labels = _binarize_medmnist_labels(raw_ds.labels, sub_cfg)
        tf = build_transforms(
            image_size=image_size,
            split=split_name,
            robust_aug=robust_aug,
            robust_cfg=robust_cfg,
            seed=seed,
        )
        split_datasets[split_name] = MedicalImageDataset(
            images=imgs,
            labels=labels,
            class_names=class_names,
            transform=tf,
        )

    class_weights = compute_class_weights(split_datasets["train"].labels, num_classes)
    return DatasetBundle(
        name=subset_key,
        modality=sub_cfg.get("modality", "multi"),
        class_names=class_names,
        num_classes=num_classes,
        train=split_datasets["train"],
        val=split_datasets["val"],
        test=split_datasets["test"],
        class_weights=class_weights,
        metadata={"source": "medmnist_v2", "download_size": download_size, "task": task},
    )


def _build_csv_split_bundle(
    cfg: dict[str, Any],
    robust_aug: bool = False,
    robust_cfg: dict[str, Any] | None = None,
) -> DatasetBundle:
    split_file = resolve_path(cfg["split_file"])
    name = cfg["name"]
    if not split_file.exists():
        raise FileNotFoundError(
            f"Split CSV for '{name}' not found at {split_file}.\n"
            f"1) Download dataset via `python scripts/download_data.py {name}` (see data/README.md).\n"
            f"2) Generate splits via `python scripts/make_splits.py --dataset {name}`."
        )

    df = pd.read_csv(split_file)
    task = cfg.get("task", "binary")
    class_names = cfg["class_names_binary"] if task == "binary" else cfg["class_names_multiclass"]
    num_classes = len(class_names)
    image_size = int(cfg.get("image_size", 224))
    seed = int(cfg.get("seed", 42))

    split_datasets: dict[str, MedicalImageDataset] = {}
    for split_name in ("train", "val", "test"):
        sub_df = df[df["split"] == split_name].reset_index(drop=True)
        tf = build_transforms(
            image_size=image_size,
            split=split_name,
            robust_aug=robust_aug,
            robust_cfg=robust_cfg,
            seed=seed,
        )
        split_datasets[split_name] = MedicalImageDataset(
            images=sub_df["image_path"].astype(str).tolist(),
            labels=sub_df["label"].astype(int).tolist(),
            class_names=class_names,
            transform=tf,
            metadata_df=sub_df,
        )

    class_weights = compute_class_weights(split_datasets["train"].labels, num_classes)
    return DatasetBundle(
        name=name,
        modality=cfg.get("modality", "unknown"),
        class_names=class_names,
        num_classes=num_classes,
        train=split_datasets["train"],
        val=split_datasets["val"],
        test=split_datasets["test"],
        class_weights=class_weights,
        metadata={"source": name, "split_file": str(split_file), "task": task},
    )


def build_external_shift_dataset(
    primary_cfg: dict[str, Any],
) -> MedicalImageDataset | None:
    """Build the external distribution-shift test-only dataset if present on disk.

    Returns ``None`` with a warning log if the external dataset has not been downloaded.
    """
    ext = primary_cfg.get("external_shift")
    if not ext:
        return None

    ext_name = ext["name"]
    image_size = int(primary_cfg.get("image_size", 224))
    tf = build_transforms(image_size=image_size, split="test")

    if ext_name == "ph2":
        meta_path = resolve_path(ext["metadata_file"])
        if not meta_path.exists():
            logger.warning(
                "External shift dataset PH2 not found at %s; skipping external shift eval.",
                meta_path,
            )
            return None
        df = pd.read_csv(meta_path)
        mapping = ext["label_mapping"]
        labels = df["label_name"].map(mapping).astype(int).tolist()
        paths = df["image_path"].astype(str).tolist()
        return MedicalImageDataset(
            images=paths,
            labels=labels,
            class_names=primary_cfg.get("class_names_binary", ["other", "melanoma"]),
            transform=tf,
            metadata_df=df,
        )

    if ext_name == "kermany":
        test_dir = resolve_path(ext["test_dir"])
        if not test_dir.exists():
            logger.warning(
                "External shift dataset Kermany not found at %s; skipping external shift eval.",
                test_dir,
            )
            return None
        mapping = ext["label_mapping"]
        paths: list[str] = []
        labels: list[int] = []
        for folder_name, label_val in mapping.items():
            folder = test_dir / folder_name
            if folder.exists():
                for img_p in sorted(folder.iterdir()):
                    if img_p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        paths.append(str(img_p))
                        labels.append(int(label_val))
        if not paths:
            return None
        return MedicalImageDataset(
            images=paths,
            labels=labels,
            class_names=primary_cfg.get("class_names_binary", ["normal", "pneumonia"]),
            transform=tf,
        )

    return None


def build_dataset(
    name_or_path: str | Path,
    subset: str | None = None,
    robust_aug: bool = False,
    robust_cfg: dict[str, Any] | None = None,
) -> DatasetBundle:
    """Unified entry point to load any configured dataset via YAML registry."""
    key = str(name_or_path).lower()
    cfg = load_dataset_config(name_or_path)

    if cfg.get("name") == "medmnist" or key in {"dermamnist", "pneumoniamnist", "retinamnist"}:
        chosen_subset = subset or (key if key in cfg.get("subsets", {}) else "dermamnist")
        return _build_medmnist_bundle(
            cfg=cfg,
            subset=chosen_subset,
            robust_aug=robust_aug,
            robust_cfg=robust_cfg,
        )

    return _build_csv_split_bundle(cfg=cfg, robust_aug=robust_aug, robust_cfg=robust_cfg)


def list_registered_datasets() -> list[str]:
    """Return all dataset keys recognized by the registry."""
    return [
        "dermamnist",
        "pneumoniamnist",
        "retinamnist",
        "ham10000",
        "nih",
        "aptos",
    ]
