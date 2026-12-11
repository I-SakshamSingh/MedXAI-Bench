import { useId, useState } from "react";
import { AlertTriangle, CheckCircle2, ImagePlus, Loader2, Sparkles } from "lucide-react";
import { fetchSampleImageFile, runPerturbCompare } from "../api";
import type {
  DatasetInfo,
  ModelInfo,
  PerturbCompareResponse,
  PerturbationInfo,
} from "../types";

interface InteractiveViewProps {
  datasets: DatasetInfo[];
  models: ModelInfo[];
  perturbations: PerturbationInfo[];
  explainers: string[];
}

export function InteractiveView({
  datasets,
  models,
  perturbations,
  explainers,
}: InteractiveViewProps) {
  const formId = useId();
  const availableDatasets = datasets.filter((d) => d.available_models.length > 0);
  const defaultDataset = availableDatasets[0]?.name ?? datasets[0]?.name ?? "dermamnist";

  const [dataset, setDataset] = useState<string>(defaultDataset);
  const [model, setModel] = useState<string>(
    availableDatasets[0]?.available_models[0] ?? models[0]?.name ?? "resnet50"
  );
  const [explainer, setExplainer] = useState<string>(explainers[0] ?? "gradcam");
  const [perturbation, setPerturbation] = useState<string>(
    perturbations[0]?.name ?? "gaussian_noise"
  );
  const [severity, setSeverity] = useState<number>(3);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PerturbCompareResponse | null>(null);

  const selectedDatasetObj = datasets.find((d) => d.name === dataset);
  const availableModelsForDataset = selectedDatasetObj?.available_models ?? [];

  function handleFileChange(selected: File | null) {
    if (!selected) return;
    setFile(selected);
    setError(null);
    const url = URL.createObjectURL(selected);
    setPreviewUrl(url);
  }

  async function handleLoadSample() {
    setError(null);
    try {
      const sampleDs = ["dermamnist", "pneumoniamnist", "retinamnist"].includes(dataset)
        ? dataset
        : "dermamnist";
      const sampleFile = await fetchSampleImageFile(sampleDs, 0);
      handleFileChange(sampleFile);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load sample image.");
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) {
      setError("Please upload an image or load a sample image before running analysis.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const resp = await runPerturbCompare({
        file,
        dataset,
        model,
        explainer,
        perturbation,
        severity,
      });
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <section className="lg:col-span-4">
        <form
          onSubmit={handleSubmit}
          aria-labelledby={`${formId}-heading`}
          className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-sm"
        >
          <h2 id={`${formId}-heading`} className="text-lg font-semibold text-slate-100">
            Experiment Configuration
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Upload a medical image, choose a trained model and explainer, and test explanation
            consistency under synthetic corruption.
          </p>

          <div className="mt-4 space-y-4">
            <div>
              <label
                htmlFor={`${formId}-file`}
                className="block text-sm font-medium text-slate-200"
              >
                Medical Image (PNG / JPEG)
              </label>
              <div className="mt-1.5 flex flex-col gap-2 rounded-lg border border-dashed border-slate-700 bg-slate-950/60 p-3">
                <input
                  id={`${formId}-file`}
                  name="file"
                  type="file"
                  accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff"
                  onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
                  className="block w-full text-xs text-slate-300 file:mr-3 file:min-h-10 file:cursor-pointer file:rounded-md file:border-0 file:bg-sky-600 file:px-3 file:py-2 file:text-xs file:font-semibold file:text-white hover:file:bg-sky-500"
                />
                <button
                  type="button"
                  onClick={handleLoadSample}
                  className="inline-flex min-h-11 items-center justify-center gap-2 rounded-md border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
                >
                  <ImagePlus className="h-4 w-4 text-sky-400" aria-hidden="true" />
                  Load MedMNIST Test Sample
                </button>
              </div>
              {previewUrl && (
                <div className="mt-2 flex items-center gap-3 rounded-md bg-slate-950/80 p-2">
                  <img
                    src={previewUrl}
                    alt="Uploaded medical input preview"
                    className="h-12 w-12 rounded object-cover"
                  />
                  <span className="truncate text-xs text-slate-300">{file?.name}</span>
                </div>
              )}
            </div>

            <div>
              <label
                htmlFor={`${formId}-dataset`}
                className="block text-sm font-medium text-slate-200"
              >
                Dataset Checkpoint
              </label>
              <select
                id={`${formId}-dataset`}
                name="dataset"
                value={dataset}
                onChange={(e) => {
                  const nextDs = e.target.value;
                  setDataset(nextDs);
                  const nextModels = datasets.find((d) => d.name === nextDs)?.available_models ?? [];
                  if (nextModels.length > 0 && !nextModels.includes(model)) {
                    setModel(nextModels[0]);
                  }
                }}
                className="mt-1 min-h-12 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                {datasets.map((d) => (
                  <option
                    key={d.name}
                    value={d.name}
                    disabled={d.available_models.length === 0}
                  >
                    {d.display_name}
                    {d.is_verification_only ? " (Demo / Verification)" : ""}
                    {d.available_models.length === 0 ? " [No checkpoint]" : ""}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor={`${formId}-model`}
                className="block text-sm font-medium text-slate-200"
              >
                Model Backbone
              </label>
              <select
                id={`${formId}-model`}
                name="model"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="mt-1 min-h-12 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                {models.map((m) => (
                  <option
                    key={m.name}
                    value={m.name}
                    disabled={
                      availableModelsForDataset.length > 0 &&
                      !availableModelsForDataset.includes(m.name)
                    }
                  >
                    {m.display_name} ({m.target_layer})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor={`${formId}-explainer`}
                className="block text-sm font-medium text-slate-200"
              >
                Saliency Explainer
              </label>
              <select
                id={`${formId}-explainer`}
                name="explainer"
                value={explainer}
                onChange={(e) => setExplainer(e.target.value)}
                className="mt-1 min-h-12 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                {explainers.map((exp) => (
                  <option key={exp} value={exp}>
                    {exp}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor={`${formId}-perturbation`}
                className="block text-sm font-medium text-slate-200"
              >
                Perturbation Type
              </label>
              <select
                id={`${formId}-perturbation`}
                name="perturbation"
                value={perturbation}
                onChange={(e) => setPerturbation(e.target.value)}
                aria-describedby={`${formId}-pert-desc`}
                className="mt-1 min-h-12 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                {perturbations.map((p) => (
                  <option key={p.name} value={p.name}>
                    {p.name}
                  </option>
                ))}
              </select>
              <p id={`${formId}-pert-desc`} className="mt-1 text-xs text-slate-400">
                {perturbations.find((p) => p.name === perturbation)?.description}
              </p>
            </div>

            <div>
              <div className="flex items-center justify-between">
                <label
                  htmlFor={`${formId}-severity`}
                  className="text-sm font-medium text-slate-200"
                >
                  Corruption Severity
                </label>
                <span className="rounded bg-sky-950 px-2 py-0.5 text-xs font-semibold text-sky-300">
                  Level {severity} / 5
                </span>
              </div>
              <input
                id={`${formId}-severity`}
                name="severity"
                type="range"
                min={1}
                max={5}
                step={1}
                value={severity}
                onChange={(e) => setSeverity(Number(e.target.value))}
                className="mt-2 w-full accent-sky-400"
              />
            </div>

            {error && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-950/60 p-3 text-xs text-rose-200"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" aria-hidden="true" />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="inline-flex min-h-12 w-full items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Running Saliency Comparison...
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" aria-hidden="true" />
                  Run Perturbation Analysis
                </>
              )}
            </button>
          </div>
        </form>
      </section>

      <section className="space-y-6 lg:col-span-8" aria-live="polite">
        {!result ? (
          <div className="flex h-full min-h-96 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-8 text-center">
            <Sparkles className="h-10 w-10 text-sky-400" aria-hidden="true" />
            <h2 className="mt-3 text-lg font-semibold text-slate-200">
              Side-by-Side Explanation Robustness Inspector
            </h2>
            <p className="mt-1 max-w-md text-sm text-slate-400">
              Upload an image or load a MedMNIST sample on the left to compare clean vs. perturbed
              predictions, Grad-CAM/SHAP/IG heatmaps, and consistency metrics.
            </p>
          </div>
        ) : (
          <>
            {/* Consistency & Stability Scorecard */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold text-slate-100">
                  Consistency &amp; Stability Metrics
                </h2>
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                    result.consistency.pred_flipped
                      ? "bg-rose-950 text-rose-300 ring-1 ring-rose-500/40"
                      : "bg-emerald-950 text-emerald-300 ring-1 ring-emerald-500/40"
                  }`}
                >
                  {result.consistency.pred_flipped ? (
                    <>
                      <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                      Prediction Flipped
                    </>
                  ) : (
                    <>
                      <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Prediction Stable
                    </>
                  )}
                </span>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-5">
                <MetricTile label="SSIM" value={result.consistency.ssim.toFixed(3)} />
                <MetricTile label="Spearman ρ" value={result.consistency.spearman.toFixed(3)} />
                <MetricTile label="Top-k IoU" value={result.consistency.topk_iou.toFixed(3)} />
                <MetricTile label="Cosine Sim" value={result.consistency.cosine.toFixed(3)} />
                <MetricTile
                  label="Conf. Δ"
                  value={`${result.consistency.confidence_change >= 0 ? "+" : ""}${(
                    result.consistency.confidence_change * 100
                  ).toFixed(1)}%`}
                />
              </div>
            </div>

            {/* Side-by-Side Clean vs Perturbed */}
            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              <ComparisonCard
                title="Clean Input & Explanation"
                imageSrc={result.clean_image_b64}
                heatmapSrc={result.clean_heatmap_b64}
                prediction={result.clean_prediction}
                explainer={result.explainer}
              />
              <ComparisonCard
                title={`Perturbed (${result.perturbation}, Sev ${result.severity})`}
                imageSrc={result.perturbed_image_b64}
                heatmapSrc={result.perturbed_heatmap_b64}
                prediction={result.perturbed_prediction}
                explainer={result.explainer}
              />
            </div>
          </>
        )}
      </section>
    </div>
  );
}

function MetricTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
      <div className="text-xs text-slate-400">{label}</div>
      <div className="mt-1 font-mono text-lg font-bold text-sky-300">{value}</div>
    </div>
  );
}

function ComparisonCard({
  title,
  imageSrc,
  heatmapSrc,
  prediction,
  explainer,
}: {
  title: string;
  imageSrc: string;
  heatmapSrc: string;
  prediction: PerturbCompareResponse["clean_prediction"];
  explainer: string;
}) {
  return (
    <article className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
      <div className="mt-3 grid grid-cols-2 gap-3">
        <figure className="space-y-1">
          <img
            src={imageSrc}
            alt={`${title} input image`}
            className="aspect-square w-full rounded-lg border border-slate-800 object-cover"
          />
          <figcaption className="text-center text-xs text-slate-400">Input (224×224)</figcaption>
        </figure>
        <figure className="space-y-1">
          <img
            src={heatmapSrc}
            alt={`${title} ${explainer} saliency overlay`}
            className="aspect-square w-full rounded-lg border border-slate-800 object-cover"
          />
          <figcaption className="text-center text-xs text-slate-400">
            {explainer} overlay
          </figcaption>
        </figure>
      </div>

      <div className="mt-4 space-y-2 border-t border-slate-800 pt-3">
        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-400">Predicted Class:</span>
          <span className="font-semibold text-slate-100">
            {prediction.predicted_class} ({(prediction.confidence * 100).toFixed(1)}%)
          </span>
        </div>
        <div className="space-y-1.5">
          {prediction.probabilities.map((p) => (
            <div key={p.class_name} className="space-y-0.5">
              <div className="flex justify-between text-xs text-slate-300">
                <span>{p.class_name}</span>
                <span className="font-mono">{(p.probability * 100).toFixed(1)}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-sky-500"
                  style={{ width: `${Math.max(2, p.probability * 100)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </article>
  );
}
