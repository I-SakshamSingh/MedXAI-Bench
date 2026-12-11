"""API tests for the FastAPI backend endpoints."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend.main import app


def _make_png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, color=(140, 90, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    with TestClient(app) as client:
        yield client


def test_health_models_datasets_endpoints(api_client: TestClient) -> None:
    health = api_client.get("/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "ok"
    assert "dermamnist/resnet50" in h_data["loaded_checkpoints"]

    models = api_client.get("/models")
    assert models.status_code == 200
    model_names = {m["name"] for m in models.json()}
    assert {"resnet50", "densenet121", "vit_small"}.issubset(model_names)

    datasets = api_client.get("/datasets")
    assert datasets.status_code == 200
    ds_names = {d["name"] for d in datasets.json()}
    assert {"dermamnist", "ham10000", "nih", "aptos"}.issubset(ds_names)

    perts = api_client.get("/perturbations")
    assert perts.status_code == 200
    assert len(perts.json()) == 7

    results = api_client.get("/results")
    assert results.status_code == 200
    res_data = results.json()
    assert isinstance(res_data["baseline_training"], list)
    assert isinstance(res_data["explanation_consistency"], list)

    sample = api_client.get("/sample-image?dataset=dermamnist&index=0")
    assert sample.status_code == 200
    assert sample.headers["content-type"] == "image/png"


def test_predict_and_explain_endpoints(api_client: TestClient) -> None:
    png_bytes = _make_png_bytes()

    pred_resp = api_client.post(
        "/predict",
        files={"file": ("sample.png", png_bytes, "image/png")},
        data={"dataset": "dermamnist", "model": "resnet50"},
    )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["dataset"] == "dermamnist"
    assert len(pred_data["probabilities"]) == 2
    assert sum(p["probability"] for p in pred_data["probabilities"]) == pytest.approx(1.0, abs=1e-4)

    exp_resp = api_client.post(
        "/explain",
        files={"file": ("sample.png", png_bytes, "image/png")},
        data={"dataset": "dermamnist", "model": "resnet50", "explainer": "gradcam"},
    )
    assert exp_resp.status_code == 200
    exp_data = exp_resp.json()
    assert exp_data["heatmap_overlay_b64"].startswith("data:image/png;base64,")


def test_perturb_compare_and_validation_errors(api_client: TestClient) -> None:
    png_bytes = _make_png_bytes()

    cmp_resp = api_client.post(
        "/perturb-compare",
        files={"file": ("sample.png", png_bytes, "image/png")},
        data={
            "dataset": "dermamnist",
            "model": "resnet50",
            "explainer": "gradcam",
            "perturbation": "gaussian_noise",
            "severity": "3",
        },
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert cmp_data["clean_heatmap_b64"].startswith("data:image/png;base64,")
    assert cmp_data["perturbed_heatmap_b64"].startswith("data:image/png;base64,")
    assert -1.0 <= cmp_data["consistency"]["ssim"] <= 1.0
    assert 0.0 <= cmp_data["consistency"]["topk_iou"] <= 1.0

    # Invalid file type
    bad_type = api_client.post(
        "/predict",
        files={"file": ("bad.txt", b"not an image", "text/plain")},
        data={"dataset": "dermamnist", "model": "resnet50"},
    )
    assert bad_type.status_code == 400

    # Missing checkpoint
    missing_ckpt = api_client.post(
        "/predict",
        files={"file": ("sample.png", png_bytes, "image/png")},
        data={"dataset": "ham10000", "model": "resnet50"},
    )
    assert missing_ckpt.status_code == 404

    # Invalid severity
    bad_sev = api_client.post(
        "/perturb-compare",
        files={"file": ("sample.png", png_bytes, "image/png")},
        data={
            "dataset": "dermamnist",
            "model": "resnet50",
            "explainer": "gradcam",
            "perturbation": "gaussian_noise",
            "severity": "99",
        },
    )
    assert bad_sev.status_code == 400
