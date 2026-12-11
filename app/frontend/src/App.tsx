import { useEffect, useState } from "react";
import { Activity, BarChart3, ShieldAlert } from "lucide-react";
import { fetchMetadata } from "./api";
import { InteractiveView } from "./components/InteractiveView";
import { ResultsView } from "./components/ResultsView";
import type { DatasetInfo, ModelInfo, PerturbationInfo } from "./types";

type TabKey = "inspector" | "results";

export function App() {
  const [tab, setTab] = useState<TabKey>("inspector");
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [perturbations, setPerturbations] = useState<PerturbationInfo[]>([]);
  const [explainers, setExplainers] = useState<string[]>([]);
  const [metaError, setMetaError] = useState<string | null>(null);

  useEffect(() => {
    fetchMetadata()
      .then((meta) => {
        setDatasets(meta.datasets);
        setModels(meta.models);
        setPerturbations(meta.perturbations);
        setExplainers(meta.explainers);
      })
      .catch((err) => {
        setMetaError(
          err instanceof Error
            ? `Backend unreachable: ${err.message}`
            : "Failed to connect to xai-medimg API."
        );
      });
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <a href="#main-content" className="skip-link visually-hidden rounded bg-sky-600 px-3 py-2 text-sm text-white">
        Skip to main content
      </a>

      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-50">
              xai-medimg
            </h1>
            <p className="text-xs text-slate-400">
              Explainable &amp; Robust Medical Image Classification Benchmark
            </p>
          </div>

          <div className="flex items-center gap-3">
            <span
              role="note"
              className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-950/50 px-3 py-1 text-xs font-medium text-amber-200"
            >
              <ShieldAlert className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
              Research prototype. Not for clinical use.
            </span>
          </div>
        </div>

        <nav aria-label="Primary" className="mx-auto max-w-7xl px-4 sm:px-6">
          <div className="flex gap-2 border-t border-slate-800/80 py-2">
            <button
              type="button"
              onClick={() => setTab("inspector")}
              aria-current={tab === "inspector" ? "page" : undefined}
              className={`inline-flex min-h-11 items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
                tab === "inspector"
                  ? "bg-sky-600 text-white"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <Activity className="h-4 w-4" aria-hidden="true" />
              Interactive Inspector
            </button>
            <button
              type="button"
              onClick={() => setTab("results")}
              aria-current={tab === "results" ? "page" : undefined}
              className={`inline-flex min-h-11 items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
                tab === "results"
                  ? "bg-sky-600 text-white"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <BarChart3 className="h-4 w-4" aria-hidden="true" />
              Benchmark Results
            </button>
          </div>
        </nav>
      </header>

      <main id="main-content" tabIndex={-1} className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {metaError && (
          <div
            role="alert"
            className="mb-6 rounded-xl border border-rose-500/40 bg-rose-950/60 p-4 text-sm text-rose-200"
          >
            {metaError} — Start the FastAPI server with <code>make app</code>.
          </div>
        )}

        {tab === "inspector" ? (
          datasets.length > 0 ? (
            <InteractiveView
              datasets={datasets}
              models={models}
              perturbations={perturbations}
              explainers={explainers}
            />
          ) : (
            !metaError && (
              <p className="text-sm text-slate-400">Connecting to xai-medimg backend...</p>
            )
          )
        ) : (
          <ResultsView />
        )}
      </main>

      <footer className="mt-12 border-t border-slate-800 py-4 text-center text-xs text-slate-500">
        xai-medimg · Research prototype. Not for clinical use.
      </footer>
    </div>
  );
}

export default App;
