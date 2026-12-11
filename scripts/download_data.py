"""Dataset download and verification CLI for xai-medimg.

Subcommands:
    ham10000, nih, aptos, ph2, kermany, medmnist

Every subcommand supports ``--check`` to validate expected files and counts on disk.
For datasets requiring Kaggle API credentials, competition terms acceptance, or manual
registration, clear step-by-step instructions are printed instead of bypassing access controls.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from src.utils.logging import get_logger, load_yaml, resolve_path

logger = get_logger("download_data")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def _count_images(dirs: list[Path]) -> int:
    total = 0
    for d in dirs:
        if d.exists():
            total += sum(1 for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return total


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_kaggle_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_creds = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    return kaggle_json.exists() or env_creds


def _run_kaggle_download(cmd: list[str], dest_dir: Path) -> None:
    if not _has_kaggle_credentials():
        logger.error(
            "Kaggle credentials not found. Place kaggle.json in ~/.kaggle/kaggle.json "
            "or set KAGGLE_USERNAME and KAGGLE_KEY."
        )
        sys.exit(1)
    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def handle_medmnist(args: argparse.Namespace) -> int:
    """Download or verify MedMNIST v2 subsets (DermaMNIST, PneumoniaMNIST, RetinaMNIST)."""
    import medmnist
    from medmnist import INFO

    cfg = load_yaml("configs/dataset_medmnist.yaml")
    root_dir = resolve_path(cfg["data_dir"])
    root_dir.mkdir(parents=True, exist_ok=True)
    size = int(args.size or cfg.get("download_size", 64))
    subsets = list(cfg.get("subsets", {}).keys())

    if args.check:
        missing = []
        for sub in subsets:
            npz_path = root_dir / f"{sub}_{size}.npz"
            if npz_path.exists():
                digest = _sha256_file(npz_path)[:12]
                logger.info(
                    "[OK] %s (%d bytes, sha256:%s...)", npz_path, npz_path.stat().st_size, digest
                )
            else:
                missing.append(str(npz_path))
        if missing:
            logger.error("Missing MedMNIST files: %s", missing)
            return 1
        logger.info("All MedMNIST v2 (%dx%d) files verified.", size, size)
        return 0

    for sub in subsets:
        flag = cfg["subsets"][sub]["medmnist_flag"]
        info = INFO[flag]
        cls = getattr(medmnist, info["python_class"])
        for split in ("train", "val", "test"):
            ds = cls(split=split, download=True, size=size, root=str(root_dir))
            logger.info("MedMNIST %s [%s] ready: %d samples", sub, split, len(ds))
    return 0


def handle_ham10000(args: argparse.Namespace) -> int:
    """Download instructions and validation for HAM10000."""
    cfg = load_yaml("configs/dataset_ham10000.yaml")
    data_dir = resolve_path(cfg["data_dir"])
    meta_file = resolve_path(cfg["metadata_file"])
    img_dirs = [resolve_path(d) for d in cfg["image_dirs"]]

    if args.check:
        n_imgs = _count_images(img_dirs)
        if not meta_file.exists() or n_imgs < 10000:
            logger.error(
                "HAM10000 check failed: metadata exists=%s, image count=%d (expected ~10,015).",
                meta_file.exists(),
                n_imgs,
            )
            return 1
        logger.info("[OK] HAM10000 verified: metadata=%s, images=%d", meta_file, n_imgs)
        return 0

    if args.download:
        _run_kaggle_download(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "kmader/skin-cancer-mnist-ham10000",
                "-p",
                str(data_dir),
                "--unzip",
            ],
            data_dir,
        )
        return 0

    print(
        "\n=== HAM10000 Manual / Kaggle Download Instructions ===\n"
        "Option A (Official Harvard Dataverse):\n"
        "  1. Visit https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T\n"
        "  2. Download HAM10000_metadata.csv and the two image zip parts.\n"
        f"  3. Extract into: {data_dir}\n\n"
        "Option B (Kaggle Mirror with your own Kaggle API token):\n"
        "  1. Create ~/.kaggle/kaggle.json from your Kaggle account settings.\n"
        "  2. Run: python scripts/download_data.py ham10000 --download\n"
        "Then validate with: python scripts/download_data.py ham10000 --check\n"
    )
    return 0


def handle_nih(args: argparse.Namespace) -> int:
    """Download instructions and validation for NIH ChestX-ray14."""
    cfg = load_yaml("configs/dataset_nih.yaml")
    data_dir = resolve_path(cfg["data_dir"])
    meta_file = resolve_path(cfg["metadata_file"])
    img_dirs = [resolve_path(d) for d in cfg["image_dirs"]]

    if args.check:
        n_imgs = _count_images(img_dirs)
        if not meta_file.exists() or n_imgs == 0:
            logger.error(
                "NIH ChestX-ray14 check failed: metadata exists=%s, image count=%d "
                "(expected ~112,120 full or ~5,606 sample).",
                meta_file.exists(),
                n_imgs,
            )
            return 1
        logger.info("[OK] NIH ChestX-ray14 verified: metadata=%s, images=%d", meta_file, n_imgs)
        return 0

    if args.download:
        slug = "nih-chest-xrays/sample" if args.sample else "nih-chest-xrays/data"
        _run_kaggle_download(
            ["kaggle", "datasets", "download", "-d", slug, "-p", str(data_dir), "--unzip"],
            data_dir,
        )
        return 0

    print(
        "\n=== NIH ChestX-ray14 Download Instructions ===\n"
        "Option A (Official NIH Clinical Center Box / Release):\n"
        "  1. Visit https://nihcc.app.box.com/v/ChestXray-NIHCC\n"
        "  2. Download Data_Entry_2017.csv, train_val_list.txt, test_list.txt, and image archives.\n"
        f"  3. Extract into: {data_dir} (images inside {data_dir / 'images'}).\n\n"
        "Option B (Kaggle Mirror / Sample ~5.6k subset):\n"
        "  - Full: python scripts/download_data.py nih --download\n"
        "  - Sample: python scripts/download_data.py nih --download --sample\n"
        "Validate with: python scripts/download_data.py nih --check\n"
    )
    return 0


def handle_aptos(args: argparse.Namespace) -> int:
    """Download instructions and validation for APTOS 2019 Blindness Detection."""
    cfg = load_yaml("configs/dataset_aptos.yaml")
    data_dir = resolve_path(cfg["data_dir"])
    meta_file = resolve_path(cfg["metadata_file"])
    img_dirs = [resolve_path(d) for d in cfg["image_dirs"]]

    if args.check:
        n_imgs = _count_images(img_dirs)
        if not meta_file.exists() or n_imgs < 3000:
            logger.error(
                "APTOS 2019 check failed: metadata exists=%s, image count=%d (expected ~3,662).",
                meta_file.exists(),
                n_imgs,
            )
            return 1
        logger.info("[OK] APTOS 2019 verified: metadata=%s, images=%d", meta_file, n_imgs)
        return 0

    if args.download:
        _run_kaggle_download(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                "aptos2019-blindness-detection",
                "-p",
                str(data_dir),
            ],
            data_dir,
        )
        return 0

    print(
        "\n=== APTOS 2019 Blindness Detection Download Instructions ===\n"
        "This Kaggle competition requires logging in and manually accepting competition rules.\n"
        "  1. Visit https://www.kaggle.com/c/aptos2019-blindness-detection/rules and accept the rules.\n"
        "  2. Download train.csv and train_images.zip (or run `--download` after accepting rules).\n"
        f"  3. Extract into: {data_dir} (images in {data_dir / 'train_images'}).\n"
        "Validate with: python scripts/download_data.py aptos --check\n"
    )
    return 0


def handle_ph2(args: argparse.Namespace) -> int:
    """Download instructions and validation for PH2 external shift dermatology dataset."""
    cfg = load_yaml("configs/dataset_ham10000.yaml")
    ext = cfg["external_shift"]
    data_dir = resolve_path(ext["data_dir"])
    meta_file = resolve_path(ext["metadata_file"])

    if args.check:
        n_imgs = _count_images([data_dir])
        if not meta_file.exists() or n_imgs < 200:
            logger.error(
                "PH2 check failed: metadata=%s (%s), images=%d (expected 200).",
                meta_file,
                meta_file.exists(),
                n_imgs,
            )
            return 1
        logger.info("[OK] PH2 verified: %d images", n_imgs)
        return 0

    print(
        "\n=== PH2 Dataset Manual Download Instructions (External Shift Test Set) ===\n"
        "  1. Visit the official PH2 page: https://www.fc.up.pt/addi/ph2%20database.html\n"
        "  2. Accept the research terms and download PH2Dataset.rar.\n"
        f"  3. Extract into {data_dir} and generate {meta_file} with columns [image_path, label_name].\n"
        "Validate with: python scripts/download_data.py ph2 --check\n"
    )
    return 0


def handle_kermany(args: argparse.Namespace) -> int:
    """Download instructions and validation for Kermany Chest X-Ray external shift dataset."""
    cfg = load_yaml("configs/dataset_nih.yaml")
    ext = cfg["external_shift"]
    data_dir = resolve_path(ext["data_dir"])
    test_dir = resolve_path(ext["test_dir"])

    if args.check:
        n_imgs = _count_images([test_dir])
        if not test_dir.exists() or n_imgs == 0:
            logger.error("Kermany check failed: test_dir=%s, images=%d", test_dir, n_imgs)
            return 1
        logger.info("[OK] Kermany test set verified: %d images", n_imgs)
        return 0

    if args.download:
        _run_kaggle_download(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "paultimothymooney/chest-xray-pneumonia",
                "-p",
                str(data_dir),
                "--unzip",
            ],
            data_dir,
        )
        return 0

    print(
        "\n=== Kermany Chest X-Ray (Pneumonia) Download Instructions (External Shift) ===\n"
        "Option A (Official Mendeley Data v2/v3):\n"
        "  1. Visit https://data.mendeley.com/datasets/rscbjbr9sj/2\n"
        f"  2. Download ChestXRay2017.zip and extract so test/NORMAL and test/PNEUMONIA sit in {data_dir}.\n\n"
        "Option B (Kaggle Mirror):\n"
        "  Run: python scripts/download_data.py kermany --download\n"
        "Validate with: python scripts/download_data.py kermany --check\n"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download or verify xai-medimg datasets.")
    subparsers = parser.add_subparsers(dest="dataset", required=True)

    for name, handler in [
        ("medmnist", handle_medmnist),
        ("ham10000", handle_ham10000),
        ("nih", handle_nih),
        ("aptos", handle_aptos),
        ("ph2", handle_ph2),
        ("kermany", handle_kermany),
    ]:
        sub = subparsers.add_parser(name, help=f"Download or check {name} dataset.")
        sub.add_argument("--check", action="store_true", help="Verify files and counts on disk.")
        if name == "medmnist":
            sub.add_argument("--size", type=int, default=64, choices=[64, 128], help="Image size.")
        if name in {"ham10000", "nih", "aptos", "kermany"}:
            sub.add_argument(
                "--download",
                action="store_true",
                help="Attempt Kaggle CLI download using your local credentials.",
            )
        if name == "nih":
            sub.add_argument(
                "--sample",
                action="store_true",
                help="Download the smaller ~5.6k Kaggle NIH sample subset.",
            )
        sub.set_defaults(func=handler)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
