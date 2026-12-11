"""Leakage-free dataset splitting utilities for HAM10000, NIH ChestX-ray14, and APTOS 2019."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.utils.logging import get_logger, resolve_path

logger = get_logger(__name__)


def verify_no_group_leakage(df: pd.DataFrame, group_col: str, split_col: str = "split") -> None:
    """Assert that no group identifier appears in more than one split.

    Args:
        df: Split dataframe containing group and split columns.
        group_col: Column name of the grouping entity (e.g., ``lesion_id``, ``Patient ID``).
        split_col: Column name containing split labels (``train``, ``val``, ``test``).

    Raises:
        ValueError: If any group straddles multiple splits.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in dataframe.")
    if split_col not in df.columns:
        raise ValueError(f"Split column '{split_col}' not found in dataframe.")

    grouped = df.groupby(group_col)[split_col].nunique()
    leaked = grouped[grouped > 1]
    if not leaked.empty:
        sample_ids = list(leaked.index[:10])
        raise ValueError(
            f"Data leakage detected! {len(leaked)} '{group_col}' entries appear in multiple splits. "
            f"Examples: {sample_ids}"
        )


def _find_image_path(
    image_id: str, image_dirs: list[Path], extensions: tuple[str, ...] = (".jpg", ".png", ".jpeg")
) -> str:
    """Locate an image file across one or more candidate directories."""
    candidate_names = (
        [image_id] if Path(image_id).suffix else [f"{image_id}{ext}" for ext in extensions]
    )
    for directory in image_dirs:
        for name in candidate_names:
            path = directory / name
            if path.exists():
                return str(path)
    # Return default expected path if not yet downloaded (useful for dry metadata checks)
    if image_dirs:
        suffix = "" if Path(image_id).suffix else extensions[0]
        return str(image_dirs[0] / f"{image_id}{suffix}")
    return image_id


def _stratified_group_split_df(
    df: pd.DataFrame,
    group_col: str,
    stratify_col: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Split a dataframe into train/val/test stratified by group-level label without group overlap."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-4):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    group_summary = (
        df.groupby(group_col)[stratify_col]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
        .reset_index()
    )
    groups = group_summary[group_col].values
    y_group = group_summary[stratify_col].values

    # Fallback gracefully if any class has <2 groups
    strat_arg = y_group if pd.Series(y_group).value_counts().min() >= 2 else None
    train_groups, temp_groups, _, temp_y = train_test_split(
        groups,
        y_group,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=strat_arg,
    )

    rel_test = test_ratio / (val_ratio + test_ratio)
    strat_temp = temp_y if pd.Series(temp_y).value_counts().min() >= 2 else None
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=rel_test,
        random_state=seed,
        stratify=strat_temp,
    )

    split_map: dict[Any, str] = {}
    for g in train_groups:
        split_map[g] = "train"
    for g in val_groups:
        split_map[g] = "val"
    for g in test_groups:
        split_map[g] = "test"

    out = df.copy()
    out["split"] = out[group_col].map(split_map)
    verify_no_group_leakage(out, group_col=group_col, split_col="split")
    return out


def make_ham10000_splits(
    cfg: dict[str, Any],
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Create stratified lesion-level train/val/test splits for HAM10000.

    Args:
        cfg: Parsed ``dataset_ham10000.yaml`` configuration.
        output_path: Optional override path to save split CSV.

    Returns:
        Dataframe with ``image_id``, ``lesion_id``, ``dx``, ``label``, ``image_path``, ``split``.
    """
    meta_path = resolve_path(cfg["metadata_file"])
    if not meta_path.exists():
        raise FileNotFoundError(
            f"HAM10000 metadata not found at {meta_path}. "
            "Run `python scripts/download_data.py ham10000` for download instructions."
        )

    df = pd.read_csv(meta_path)
    group_col = cfg.get("group_col", "lesion_id")
    id_col = cfg.get("id_col", "image_id")
    label_col = cfg.get("label_col", "dx")
    task = cfg.get("task", "binary")

    if task == "binary":
        pos = cfg.get("positive_class", "mel")
        df["label"] = (df[label_col] == pos).astype(int)
    else:
        label_map = cfg["label_map_multiclass"]
        df["label"] = df[label_col].map(label_map).astype(int)

    ratios = cfg.get("split_ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    out = _stratified_group_split_df(
        df=df,
        group_col=group_col,
        stratify_col=label_col,
        train_ratio=ratios["train"],
        val_ratio=ratios["val"],
        test_ratio=ratios["test"],
        seed=int(cfg.get("seed", 42)),
    )

    image_dirs = [resolve_path(d) for d in cfg.get("image_dirs", [])]
    out["image_path"] = (
        out[id_col]
        .astype(str)
        .apply(lambda img_id: _find_image_path(img_id, image_dirs, (".jpg", ".png")))
    )

    save_path = resolve_path(output_path or cfg["split_file"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(save_path, index=False)
    logger.info("Saved HAM10000 splits (%d rows) to %s", len(out), save_path)
    return out


def make_nih_splits(
    cfg: dict[str, Any],
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Create patient-level splits for NIH ChestX-ray14 respecting official train/test lists.

    Args:
        cfg: Parsed ``dataset_nih.yaml`` configuration.
        output_path: Optional override path to save split CSV.

    Returns:
        Split dataframe with zero ``Patient ID`` overlap across train, val, and test.
    """
    meta_path = resolve_path(cfg["metadata_file"])
    if not meta_path.exists():
        raise FileNotFoundError(
            f"NIH ChestX-ray14 metadata not found at {meta_path}. "
            "Run `python scripts/download_data.py nih` for download instructions."
        )

    df = pd.read_csv(meta_path)
    group_col = cfg.get("group_col", "Patient ID")
    id_col = cfg.get("id_col", "Image Index")
    label_col = cfg.get("label_col", "Finding Labels")
    target_finding = cfg.get("target_finding", "Effusion")
    negative_label = cfg.get("negative_label", "No Finding")

    has_target = df[label_col].astype(str).str.contains(target_finding, regex=False)
    is_negative = df[label_col].astype(str).str.strip() == negative_label
    filtered = df[has_target | is_negative].copy()
    filtered["label"] = has_target.loc[filtered.index].astype(int)

    train_val_path = resolve_path(cfg["train_val_list"])
    test_path = resolve_path(cfg["test_list"])
    seed = int(cfg.get("seed", 42))
    val_ratio = float(cfg.get("val_ratio_from_trainval", 0.15))

    if train_val_path.exists() and test_path.exists():
        train_val_ids = set(train_val_path.read_text(encoding="utf-8").splitlines())
        test_ids = set(test_path.read_text(encoding="utf-8").splitlines())

        test_df = filtered[filtered[id_col].isin(test_ids)].copy()
        test_df["split"] = "test"
        test_patients = set(test_df[group_col].unique())

        # Remove any overlapping patients from train_val just in case
        tv_df = filtered[
            filtered[id_col].isin(train_val_ids) & ~filtered[group_col].isin(test_patients)
        ].copy()

        tv_patients = tv_df.groupby(group_col)["label"].max().reset_index()
        strat = (
            tv_patients["label"].values if tv_patients["label"].value_counts().min() >= 2 else None
        )
        tr_pats, val_pats = train_test_split(
            tv_patients[group_col].values,
            test_size=val_ratio,
            random_state=seed,
            stratify=strat,
        )
        tr_set = set(tr_pats)
        tv_df["split"] = np.where(tv_df[group_col].isin(tr_set), "train", "val")
        out = pd.concat([tv_df, test_df], ignore_index=True)
    else:
        logger.warning(
            "Official train_val_list.txt / test_list.txt not found; splitting by Patient ID."
        )
        out = _stratified_group_split_df(
            df=filtered,
            group_col=group_col,
            stratify_col="label",
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
        )

    max_samples = cfg.get("max_samples")
    if max_samples is not None and len(out) > int(max_samples):
        # Subsample at patient level to keep splits leak-free and proportional
        rng = np.random.default_rng(seed)
        keep_indices: list[int] = []
        total = len(out)
        for sp in ["train", "val", "test"]:
            sp_df = out[out["split"] == sp]
            target_n = max(1, int(round(int(max_samples) * len(sp_df) / total)))
            pats = sp_df[group_col].unique().copy()
            rng.shuffle(pats)
            chosen_pats: list[Any] = []
            running = 0
            pat_counts = sp_df.groupby(group_col).size().to_dict()
            for p in pats:
                chosen_pats.append(p)
                running += pat_counts[p]
                if running >= target_n:
                    break
            keep_indices.extend(sp_df[sp_df[group_col].isin(chosen_pats)].index.tolist())
        out = out.loc[keep_indices].reset_index(drop=True)

    verify_no_group_leakage(out, group_col=group_col, split_col="split")

    image_dirs = [resolve_path(d) for d in cfg.get("image_dirs", [])]
    out["image_path"] = (
        out[id_col]
        .astype(str)
        .apply(lambda img_id: _find_image_path(img_id, image_dirs, (".png", ".jpg")))
    )

    save_path = resolve_path(output_path or cfg["split_file"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(save_path, index=False)
    logger.info("Saved NIH splits (%d rows) to %s", len(out), save_path)
    return out


def cluster_phashes(phashes: dict[str, imagehash.ImageHash], threshold: int = 4) -> dict[str, int]:
    """Cluster image IDs whose perceptual hashes are within ``threshold`` Hamming distance.

    Args:
        phashes: Mapping of image_id -> ImageHash.
        threshold: Maximum Hamming distance to treat two images as near-duplicates.

    Returns:
        Mapping of image_id -> integer cluster/group ID.
    """
    keys = list(phashes.keys())
    parent = list(range(len(keys)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes = [phashes[k] for k in keys]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if (hashes[i] - hashes[j]) <= threshold:
                union(i, j)

    root_to_gid: dict[int, int] = {}
    result: dict[str, int] = {}
    for idx, key in enumerate(keys):
        r = find(idx)
        if r not in root_to_gid:
            root_to_gid[r] = len(root_to_gid)
        result[key] = root_to_gid[r]
    return result


def make_aptos_splits(
    cfg: dict[str, Any],
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Create perceptual-hash deduplicated splits for APTOS 2019.

    Since APTOS 2019 lacks patient IDs, near-duplicate fundus images are clustered
    via ``imagehash.phash`` before stratified splitting.
    """
    meta_path = resolve_path(cfg["metadata_file"])
    if not meta_path.exists():
        raise FileNotFoundError(
            f"APTOS 2019 metadata not found at {meta_path}. "
            "Run `python scripts/download_data.py aptos` for download instructions."
        )

    df = pd.read_csv(meta_path)
    id_col = cfg.get("id_col", "id_code")
    label_col = cfg.get("label_col", "diagnosis")
    image_dirs = [resolve_path(d) for d in cfg.get("image_dirs", [])]

    df["image_path"] = (
        df[id_col]
        .astype(str)
        .apply(lambda img_id: _find_image_path(img_id, image_dirs, (".png", ".jpg")))
    )

    if cfg.get("task", "binary") == "binary":
        thresh = int(cfg.get("referable_threshold", 2))
        df["label"] = (df[label_col].astype(int) >= thresh).astype(int)
    else:
        df["label"] = df[label_col].astype(int)

    if cfg.get("deduplicate_phash", True):
        phashes: dict[str, imagehash.ImageHash] = {}
        for _, row in df.iterrows():
            img_p = Path(row["image_path"])
            if img_p.exists():
                with Image.open(img_p) as im:
                    phashes[str(row[id_col])] = imagehash.phash(im.convert("RGB"))
        if len(phashes) == len(df):
            group_map = cluster_phashes(phashes, threshold=int(cfg.get("phash_threshold", 4)))
            df["phash_group_id"] = df[id_col].astype(str).map(group_map)
            df["phash_hex"] = df[id_col].astype(str).map(lambda k: str(phashes[k]))
        else:
            logger.warning(
                "Some APTOS images missing on disk (%d/%d found); falling back to row IDs.",
                len(phashes),
                len(df),
            )
            df["phash_group_id"] = np.arange(len(df))
    else:
        df["phash_group_id"] = np.arange(len(df))

    ratios = cfg.get("split_ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    out = _stratified_group_split_df(
        df=df,
        group_col="phash_group_id",
        stratify_col=label_col,
        train_ratio=ratios["train"],
        val_ratio=ratios["val"],
        test_ratio=ratios["test"],
        seed=int(cfg.get("seed", 42)),
    )

    save_path = resolve_path(output_path or cfg["split_file"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(save_path, index=False)
    logger.info("Saved APTOS splits (%d rows) to %s", len(out), save_path)
    return out


def exclude_ham10000_from_isic2019(
    isic_metadata_path: str | Path,
    ham_metadata_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """Filter ISIC 2019 metadata to exclude any image IDs present in HAM10000.

    Documented external-shift verification step to ensure zero overlap between
    HAM10000 training data and ISIC 2019 evaluation images.
    """
    isic_df = pd.read_csv(resolve_path(isic_metadata_path))
    ham_df = pd.read_csv(resolve_path(ham_metadata_path))
    ham_ids = set(ham_df["image_id"].astype(str).str.strip())
    isic_id_col = "image" if "image" in isic_df.columns else isic_df.columns[0]
    filtered = isic_df[~isic_df[isic_id_col].astype(str).str.strip().isin(ham_ids)].copy()

    out_path = resolve_path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(out_path, index=False)
    logger.info(
        "ISIC 2019 overlap exclusion: %d -> %d rows (excluded %d HAM10000 IDs).",
        len(isic_df),
        len(filtered),
        len(isic_df) - len(filtered),
    )
    return filtered
