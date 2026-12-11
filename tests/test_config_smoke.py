"""Smoke tests for Phase 1 repository scaffold and YAML configurations."""

from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

EXPECTED_CONFIGS = [
    "dataset_ham10000.yaml",
    "dataset_nih.yaml",
    "dataset_aptos.yaml",
    "dataset_medmnist.yaml",
    "model_resnet50.yaml",
    "model_densenet121.yaml",
    "model_vit_small.yaml",
    "robustness.yaml",
]


def test_expected_configs_exist_and_parse() -> None:
    """Verify every expected YAML config exists and loads as a non-empty dict."""
    for filename in EXPECTED_CONFIGS:
        path = CONFIG_DIR / filename
        assert path.exists(), f"Missing config file: {path}"
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert isinstance(data, dict) and len(data) > 0
