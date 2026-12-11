"""Tests for dataset splitting and zero group/patient leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.splits import (
    exclude_ham10000_from_isic2019,
    make_aptos_splits,
    make_ham10000_splits,
    make_nih_splits,
    verify_no_group_leakage,
)


def test_verify_no_group_leakage_raises_on_overlap() -> None:
    df = pd.DataFrame(
        {
            "lesion_id": ["L1", "L1", "L2", "L3"],
            "split": ["train", "test", "val", "train"],
        }
    )
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_no_group_leakage(df, group_col="lesion_id")


def test_ham10000_split_zero_lesion_overlap(tmp_path: Path) -> None:
    # Synthetic HAM10000-like metadata with multiple images per lesion_id
    rows = []
    classes = ["nv", "mel", "bkl", "bcc"]
    for lesion_idx in range(40):
        dx = classes[lesion_idx % len(classes)]
        n_imgs = 3 if lesion_idx % 2 == 0 else 1
        for k in range(n_imgs):
            rows.append(
                {
                    "lesion_id": f"HAM_{lesion_idx:04d}",
                    "image_id": f"ISIC_{lesion_idx:04d}_{k}",
                    "dx": dx,
                }
            )
    meta_path = tmp_path / "HAM10000_metadata.csv"
    pd.DataFrame(rows).to_csv(meta_path, index=False)

    split_out = tmp_path / "ham_splits.csv"
    cfg = {
        "metadata_file": str(meta_path),
        "image_dirs": [str(tmp_path)],
        "split_file": str(split_out),
        "group_col": "lesion_id",
        "id_col": "image_id",
        "label_col": "dx",
        "task": "binary",
        "positive_class": "mel",
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "seed": 42,
    }
    df = make_ham10000_splits(cfg)
    assert split_out.exists()
    assert set(df["split"].unique()) == {"train", "val", "test"}
    verify_no_group_leakage(df, group_col="lesion_id")

    # Double-check explicitly across split intersections
    train_l = set(df[df["split"] == "train"]["lesion_id"])
    val_l = set(df[df["split"] == "val"]["lesion_id"])
    test_l = set(df[df["split"] == "test"]["lesion_id"])
    assert train_l.isdisjoint(val_l)
    assert train_l.isdisjoint(test_l)
    assert val_l.isdisjoint(test_l)


def test_nih_split_zero_patient_leakage(tmp_path: Path) -> None:
    rows = []
    train_val_imgs = []
    test_imgs = []
    for p_idx in range(30):
        pid = 1000 + p_idx
        finding = "Effusion" if p_idx % 3 == 0 else "No Finding"
        is_test = p_idx >= 24
        for img_k in range(2):
            img_name = f"{pid:08d}_{img_k:03d}.png"
            rows.append(
                {
                    "Image Index": img_name,
                    "Finding Labels": finding,
                    "Patient ID": pid,
                }
            )
            if is_test:
                test_imgs.append(img_name)
            else:
                train_val_imgs.append(img_name)

    meta_path = tmp_path / "Data_Entry_2017.csv"
    tv_path = tmp_path / "train_val_list.txt"
    te_path = tmp_path / "test_list.txt"
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    tv_path.write_text("\n".join(train_val_imgs), encoding="utf-8")
    te_path.write_text("\n".join(test_imgs), encoding="utf-8")

    split_out = tmp_path / "nih_splits.csv"
    cfg = {
        "metadata_file": str(meta_path),
        "train_val_list": str(tv_path),
        "test_list": str(te_path),
        "image_dirs": [str(tmp_path)],
        "split_file": str(split_out),
        "group_col": "Patient ID",
        "id_col": "Image Index",
        "label_col": "Finding Labels",
        "target_finding": "Effusion",
        "negative_label": "No Finding",
        "val_ratio_from_trainval": 0.2,
        "max_samples": 40,
        "seed": 42,
    }
    df = make_nih_splits(cfg)
    verify_no_group_leakage(df, group_col="Patient ID")


def test_aptos_phash_dedup_keeps_near_duplicates_together(tmp_path: Path) -> None:
    img_dir = tmp_path / "train_images"
    img_dir.mkdir()
    rng = np.random.default_rng(7)
    rows = []
    for i in range(15):
        base = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        id_a = f"img_{i}_a"
        Image.fromarray(base).save(img_dir / f"{id_a}.png")
        rows.append({"id_code": id_a, "diagnosis": i % 5})

        # Near-duplicate (tiny pixel perturbation) for first 5 pairs
        if i < 5:
            dup = np.clip(base.astype(np.int16) + 1, 0, 255).astype(np.uint8)
            id_b = f"img_{i}_b"
            Image.fromarray(dup).save(img_dir / f"{id_b}.png")
            rows.append({"id_code": id_b, "diagnosis": i % 5})

    meta_path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    split_out = tmp_path / "aptos_splits.csv"

    cfg = {
        "metadata_file": str(meta_path),
        "image_dirs": [str(img_dir)],
        "split_file": str(split_out),
        "id_col": "id_code",
        "label_col": "diagnosis",
        "task": "binary",
        "referable_threshold": 2,
        "deduplicate_phash": True,
        "phash_threshold": 4,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "seed": 42,
    }
    df = make_aptos_splits(cfg)
    verify_no_group_leakage(df, group_col="phash_group_id")
    # Verify exact near-duplicate pair shares same split
    for i in range(5):
        s_a = df.loc[df["id_code"] == f"img_{i}_a", "split"].iloc[0]
        s_b = df.loc[df["id_code"] == f"img_{i}_b", "split"].iloc[0]
        assert s_a == s_b


def test_isic2019_excludes_ham10000_ids(tmp_path: Path) -> None:
    ham_df = pd.DataFrame({"image_id": ["ISIC_001", "ISIC_002"]})
    isic_df = pd.DataFrame({"image": ["ISIC_001", "ISIC_003", "ISIC_004"], "MEL": [1, 0, 1]})
    ham_p = tmp_path / "ham.csv"
    isic_p = tmp_path / "isic.csv"
    out_p = tmp_path / "isic_filtered.csv"
    ham_df.to_csv(ham_p, index=False)
    isic_df.to_csv(isic_p, index=False)

    filtered = exclude_ham10000_from_isic2019(isic_p, ham_p, out_p)
    assert list(filtered["image"]) == ["ISIC_003", "ISIC_004"]
