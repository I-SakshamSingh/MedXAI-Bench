import type {
  DatasetInfo,
  ModelInfo,
  PerturbCompareResponse,
  PerturbationInfo,
  ResultsPayload,
} from "./types";

const API_BASE =
  (import.meta.env.VITE_API_BASE as string | undefined) ||
  (window.location.port === "5173" ? "/api" : "http://localhost:8000");

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchMetadata(): Promise<{
  datasets: DatasetInfo[];
  models: ModelInfo[];
  perturbations: PerturbationInfo[];
  explainers: string[];
}> {
  const [datasets, models, perturbations, explainers] = await Promise.all([
    fetch(`${API_BASE}/datasets`).then((r) => handleJson<DatasetInfo[]>(r)),
    fetch(`${API_BASE}/models`).then((r) => handleJson<ModelInfo[]>(r)),
    fetch(`${API_BASE}/perturbations`).then((r) => handleJson<PerturbationInfo[]>(r)),
    fetch(`${API_BASE}/explainers`).then((r) => handleJson<string[]>(r)),
  ]);
  return { datasets, models, perturbations, explainers };
}

export async function fetchResults(): Promise<ResultsPayload> {
  const res = await fetch(`${API_BASE}/results`);
  return handleJson<ResultsPayload>(res);
}

export async function fetchSampleImageFile(dataset: string, index = 0): Promise<File> {
  const res = await fetch(
    `${API_BASE}/sample-image?dataset=${encodeURIComponent(dataset)}&index=${index}`
  );
  if (!res.ok) {
    throw new Error(`Could not fetch sample image for ${dataset}`);
  }
  const blob = await res.blob();
  return new File([blob], `${dataset}_sample_${index}.png`, { type: "image/png" });
}

export async function runPerturbCompare(params: {
  file: File;
  dataset: string;
  model: string;
  explainer: string;
  perturbation: string;
  severity: number;
}): Promise<PerturbCompareResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("dataset", params.dataset);
  form.append("model", params.model);
  form.append("explainer", params.explainer);
  form.append("perturbation", params.perturbation);
  form.append("severity", String(params.severity));

  const res = await fetch(`${API_BASE}/perturb-compare`, {
    method: "POST",
    body: form,
  });
  return handleJson<PerturbCompareResponse>(res);
}
