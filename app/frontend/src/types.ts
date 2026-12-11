export interface ClassProbability {
  class_name: string;
  probability: number;
}

export interface PredictionResult {
  dataset: string;
  model: string;
  predicted_class: string;
  predicted_index: number;
  confidence: number;
  probabilities: ClassProbability[];
  is_verification_only: boolean;
}

export interface ConsistencyScores {
  ssim: number;
  spearman: number;
  topk_iou: number;
  cosine: number;
  pred_flipped: boolean;
  confidence_change: number;
}

export interface PerturbCompareResponse {
  dataset: string;
  model: string;
  explainer: string;
  perturbation: string;
  severity: number;
  clean_prediction: PredictionResult;
  perturbed_prediction: PredictionResult;
  clean_image_b64: string;
  perturbed_image_b64: string;
  clean_heatmap_b64: string;
  perturbed_heatmap_b64: string;
  consistency: ConsistencyScores;
  disclaimer: string;
}

export interface DatasetInfo {
  name: string;
  display_name: string;
  modality: string;
  is_verification_only: boolean;
  available_models: string[];
}

export interface ModelInfo {
  name: string;
  display_name: string;
  target_layer: string;
  available_datasets: string[];
}

export interface PerturbationInfo {
  name: string;
  description: string;
  severities: number[];
}

export interface ResultsPayload {
  baseline_training: Record<string, unknown>[];
  perturbation_eval: Record<string, unknown>[];
  explanation_consistency: Record<string, unknown>[];
  faithfulness: Record<string, unknown>[];
  ablations: Record<string, unknown>[];
  disclaimer: string;
}
