"""CLI to generate and verify leakage-free dataset splits in data/splits/."""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from src.data.splits import (
    make_aptos_splits,
    make_ham10000_splits,
    make_nih_splits,
    verify_no_group_leakage,
)
from src.utils.logging import get_logger, load_yaml, resolve_path

logger = get_logger("make_splits")


def _check_split_file(cfg: dict, group_col: str) -> bool:
    split_path = resolve_path(cfg["split_file"])
    if not split_path.exists():
        logger.warning("Split file not present (dataset not downloaded yet): %s", split_path)
        return False
    df = pd.read_csv(split_path)
    verify_no_group_leakage(df, group_col=group_col, split_col="split")
    counts = df["split"].value_counts().to_dict()
    logger.info("[OK] %s verified (%s, zero '%s' leakage)", split_path, counts, group_col)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Create or check dataset splits.")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "ham10000", "nih", "aptos"],
        help="Target dataset to split or verify.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify existing split CSVs for zero leakage.",
    )
    args = parser.parse_args()

    targets = ["ham10000", "nih", "aptos"] if args.dataset == "all" else [args.dataset]

    for name in targets:
        cfg = load_yaml(f"configs/dataset_{name}.yaml")
        group_col = "phash_group_id" if name == "aptos" else cfg["group_col"]

        if args.check:
            _check_split_file(cfg, group_col=group_col)
            continue

        try:
            if name == "ham10000":
                make_ham10000_splits(cfg)
            elif name == "nih":
                make_nih_splits(cfg)
            elif name == "aptos":
                make_aptos_splits(cfg)
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            if args.dataset != "all":
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
