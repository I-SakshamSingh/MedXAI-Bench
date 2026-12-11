"""FastAPI application entrypoint for the xai-medimg interactive web demo."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from app.backend.schemas import (
    DatasetInfo,
    ExplainResponse,
    HealthResponse,
    ModelInfo,
    PerturbationInfo,
    PerturbCompareResponse,
    PredictionResult,
    ResultsResponse,
)
from app.backend.service import MedXAIService, encode_rgb_to_base64_png
from src.data.registry import build_dataset
from src.utils.logging import get_logger

logger = get_logger("app.main")

service = MedXAIService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load trained model checkpoints once on server startup."""
    service.load_all_checkpoints()
    yield


app = FastAPI(
    title="xai-medimg API",
    description="Explainable and Robust Medical Image Classification API (Research prototype. Not for clinical use.)",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _read_validated_image(file: UploadFile):
    raw_bytes = await file.read()
    try:
        pil_img = service.validate_and_decode_image(raw_bytes, content_type=file.content_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return service.preprocess_pil(pil_img)


def _resolve_model_entry(dataset: str, model: str):
    try:
        return service.get_entry(dataset=dataset, model=model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health status and loaded checkpoint identifiers."""
    loaded = [f"{d}/{m}" for (d, m) in sorted(service.models.keys())]
    return HealthResponse(
        status="ok",
        loaded_checkpoints=loaded,
        device=str(service.device),
    )


@app.get("/models", response_model=list[ModelInfo])
def get_models() -> list[ModelInfo]:
    """List supported model architectures and datasets with trained checkpoints."""
    return [ModelInfo(**item) for item in service.list_models_metadata()]


@app.get("/datasets", response_model=list[DatasetInfo])
def get_datasets() -> list[DatasetInfo]:
    """List configured datasets and available trained models."""
    return [DatasetInfo(**item) for item in service.list_datasets_metadata()]


@app.get("/perturbations", response_model=list[PerturbationInfo])
def get_perturbations() -> list[PerturbationInfo]:
    """List supported perturbations and severity levels."""
    return [PerturbationInfo(**item) for item in service.list_perturbations_metadata()]


@app.get("/explainers")
def get_explainers() -> list[str]:
    """List supported saliency explainers."""
    return list(
        service.robust_cfg.get(
            "explainers",
            ["gradcam", "gradcam_pp", "shap", "integrated_gradients", "random"],
        )
    )


@app.get("/results", response_model=ResultsResponse)
def get_results() -> ResultsResponse:
    """Return precomputed experiment outputs from ``outputs/metrics/``."""
    return ResultsResponse(**service.load_precomputed_results())


@app.get("/sample-image")
def get_sample_image(dataset: str = "dermamnist", index: int = 0) -> Response:
    """Return a real test image from MedMNIST as PNG for quick demo evaluation."""
    if dataset.lower() not in {"dermamnist", "pneumoniamnist", "retinamnist"}:
        raise HTTPException(
            status_code=400,
            detail="Sample images are available only for MedMNIST verification datasets (dermamnist, pneumoniamnist, retinamnist).",
        )
    try:
        bundle = build_dataset(dataset.lower())
        idx = max(0, min(index, len(bundle.test) - 1))
        pil_img = bundle.test.load_pil_image(idx).resize((224, 224))
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load sample image: {exc}") from exc


@app.post("/predict", response_model=PredictionResult)
async def predict(
    file: UploadFile = File(...),
    dataset: str = Form("dermamnist"),
    model: str = Form("resnet50"),
) -> PredictionResult:
    """Classify an uploaded medical image and return class probabilities."""
    tensor = await _read_validated_image(file)
    entry = _resolve_model_entry(dataset=dataset, model=model)
    result = service.predict_tensor(entry, tensor)
    return PredictionResult(**result)


@app.post("/explain", response_model=ExplainResponse)
async def explain(
    file: UploadFile = File(...),
    dataset: str = Form("dermamnist"),
    model: str = Form("resnet50"),
    explainer: str = Form("gradcam"),
    target_class: int | None = Form(None),
) -> ExplainResponse:
    """Generate a saliency heatmap overlay (base64 PNG) for an uploaded image."""
    tensor = await _read_validated_image(file)
    entry = _resolve_model_entry(dataset=dataset, model=model)
    pred = service.predict_tensor(entry, tensor)
    try:
        saliency, overlay_u8, resolved_idx = service.explain_tensor(
            entry, tensor, explainer_name=explainer, target_class=target_class
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    target_name = (
        entry.class_names[resolved_idx]
        if resolved_idx < len(entry.class_names)
        else f"class_{resolved_idx}"
    )
    return ExplainResponse(
        dataset=entry.dataset,
        model=entry.model_name,
        explainer=explainer,
        target_class=target_name,
        target_index=resolved_idx,
        prediction=PredictionResult(**pred),
        heatmap_overlay_b64=encode_rgb_to_base64_png(overlay_u8),
        saliency_stats={
            "min": float(np.min(saliency)),
            "max": float(np.max(saliency)),
            "mean": float(np.mean(saliency)),
        },
    )


@app.post("/perturb-compare", response_model=PerturbCompareResponse)
async def perturb_compare(
    file: UploadFile = File(...),
    dataset: str = Form("dermamnist"),
    model: str = Form("resnet50"),
    explainer: str = Form("gradcam"),
    perturbation: str = Form("gaussian_noise"),
    severity: int = Form(3),
) -> PerturbCompareResponse:
    """Compare clean vs. perturbed predictions and heatmaps with consistency metrics."""
    tensor = await _read_validated_image(file)
    entry = _resolve_model_entry(dataset=dataset, model=model)
    try:
        payload: dict[str, Any] = service.perturb_and_compare(
            entry=entry,
            clean_tensor=tensor,
            explainer_name=explainer,
            perturbation=perturbation,
            severity=severity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PerturbCompareResponse(**payload)
