"""Pydantic schemas for the xai-medimg FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    loaded_checkpoints: list[str] = Field(default_factory=list)
    device: str = "cpu"
    disclaimer: str = "Research prototype. Not for clinical use."


class ClassProbability(BaseModel):
    """Predicted probability for a single class."""

    class_name: str
    probability: float


class PredictionResult(BaseModel):
    """Model prediction output for an image."""

    dataset: str
    model: str
    predicted_class: str
    predicted_index: int
    confidence: float
    probabilities: list[ClassProbability]
    is_verification_only: bool = True


class ExplainResponse(BaseModel):
    """Response for POST /explain."""

    dataset: str
    model: str
    explainer: str
    target_class: str
    target_index: int
    prediction: PredictionResult
    heatmap_overlay_b64: str
    saliency_stats: dict[str, float]


class ConsistencyScores(BaseModel):
    """Clean vs. perturbed explanation consistency and prediction stability scores."""

    ssim: float
    spearman: float
    topk_iou: float
    cosine: float
    pred_flipped: bool
    confidence_change: float


class PerturbCompareResponse(BaseModel):
    """Response for POST /perturb-compare."""

    dataset: str
    model: str
    explainer: str
    perturbation: str
    severity: int
    clean_prediction: PredictionResult
    perturbed_prediction: PredictionResult
    clean_image_b64: str
    perturbed_image_b64: str
    clean_heatmap_b64: str
    perturbed_heatmap_b64: str
    consistency: ConsistencyScores
    disclaimer: str = "Research prototype. Not for clinical use."


class DatasetInfo(BaseModel):
    """Metadata for a configured dataset."""

    name: str
    display_name: str
    modality: str
    is_verification_only: bool
    available_models: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    """Metadata for a configured model architecture."""

    name: str
    display_name: str
    target_layer: str
    available_datasets: list[str] = Field(default_factory=list)


class PerturbationInfo(BaseModel):
    """Metadata for a supported perturbation."""

    name: str
    description: str
    severities: list[int]


class ResultsResponse(BaseModel):
    """Precomputed experiment results returned to the frontend Results view."""

    baseline_training: list[dict[str, Any]] = Field(default_factory=list)
    perturbation_eval: list[dict[str, Any]] = Field(default_factory=list)
    explanation_consistency: list[dict[str, Any]] = Field(default_factory=list)
    faithfulness: list[dict[str, Any]] = Field(default_factory=list)
    ablations: list[dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = "Research prototype. Not for clinical use."
