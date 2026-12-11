import { useEffect, useId, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Loader2 } from "lucide-react";
import { fetchResults } from "../api";
import type { ResultsPayload } from "../types";

const EXPLAINER_COLORS: Record<string, string> = {
  gradcam: "#38bdf8",
  gradcam_pp: "#34d399",
  shap: "#fbbf24",
  integrated_gradients: "#a78bfa",
  random: "#f87171",
};

export function ResultsView() {
  const filterId = useId();
  const [data, setData] = useState<ResultsPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedDataset, setSelectedDataset] = useState<string>("all");
  const [selectedModel, setSelectedModel] = useState<string>("all");

  useEffect(() => {
    fetchResults()
      .then((res) => setData(res))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load results."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="flex min-h-72 items-center justify-center gap-2 text-sm text-slate-300">
        <Loader2 className="h-5 w-5 animate-spin text-sky-400" aria-hidden="true" />
        Loading precomputed experiment results...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div
        role="alert"
        className="rounded-xl border border-rose-500/40 bg-rose-950/60 p-4 text-sm text-rose-200"
      >
        {error ?? "No experiment outputs found."}
      </div>
    );
  }

  const datasets = Array.from(
    new Set(data.explanation_consistency.map((r) => String(r.dataset)))
  ).sort();
  const models = Array.from(
    new Set(data.explanation_consistency.map((r) => String(r.model)))
  ).sort();

  const filteredConsistency = data.explanation_consistency.filter(
    (r) =>
      (selectedDataset === "all" || r.dataset === selectedDataset) &&
      (selectedModel === "all" || r.model === selectedModel)
  );

  const explainers = Array.from(new Set(filteredConsistency.map((r) => String(r.explainer))));
  const severities = [1, 2, 3, 4, 5];

  const consistencyBySeverity = severities.map((sev) => {
    const point: Record<string, string | number> = { severity: `Sev ${sev}` };
    for (const exp of explainers) {
      const matches = filteredConsistency.filter(
        (r) => Number(r.severity) === sev && r.explainer === exp
      );
      if (matches.length > 0) {
        const avgSsim =
          matches.reduce((acc, r) => acc + Number(r.ssim_mean ?? 0), 0) / matches.length;
        point[exp] = Number(avgSsim.toFixed(3));
      }
    }
    return point;
  });

  const faithfulnessRows = data.faithfulness.filter(
    (r) =>
      (selectedDataset === "all" || r.dataset === selectedDataset) &&
      (selectedModel === "all" || r.model === selectedModel)
  );
  const faithSummary = explainers.map((exp) => {
    const rows = faithfulnessRows.filter((r) => r.explainer === exp);
    const avg = (key: string) =>
      rows.length ? Number((rows.reduce((a, r) => a + Number(r[key] ?? 0), 0) / rows.length).toFixed(3)) : 0;
    return {
      explainer: exp,
      deletion_auc: avg("deletion_auc"),
      insertion_auc: avg("insertion_auc"),
    };
  });

  const isVerificationOnly = data.baseline_training.some((r) => Boolean(r.is_verification_only));

  return (
    <div className="space-y-6">
      {isVerificationOnly && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-950/40 p-4 text-xs text-amber-200">
          <strong>Pipeline Verification Mode:</strong> Currently displaying real outputs from
          MedMNIST v2 (<code>--fast</code> CPU run). Full clinical dataset numbers (HAM10000, NIH
          ChestX-ray14, APTOS 2019) appear automatically once full-scale experiments are executed.
        </div>
      )}

      {/* Filters */}
      <div className="flex flex-wrap items-end gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div>
          <label htmlFor={`${filterId}-ds`} className="block text-xs font-medium text-slate-300">
            Filter Dataset
          </label>
          <select
            id={`${filterId}-ds`}
            value={selectedDataset}
            onChange={(e) => setSelectedDataset(e.target.value)}
            className="mt-1 min-h-11 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100"
          >
            <option value="all">All Datasets</option>
            {datasets.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor={`${filterId}-mod`} className="block text-xs font-medium text-slate-300">
            Filter Model
          </label>
          <select
            id={`${filterId}-mod`}
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="mt-1 min-h-11 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100"
          >
            <option value="all">All Models</option>
            {models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Explanation Consistency (SSIM) vs. Severity
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Mean clean-vs-perturbed saliency SSIM averaged across perturbations.
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={consistencyBySeverity}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="severity" stroke="#94a3b8" fontSize={12} />
                <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    color: "#f8fafc",
                  }}
                />
                <Legend />
                {explainers.map((exp) => (
                  <Line
                    key={exp}
                    type="monotone"
                    dataKey={exp}
                    stroke={EXPLAINER_COLORS[exp] ?? "#cbd5e1"}
                    strokeWidth={2}
                    dot={{ r: 3 }}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Faithfulness: Deletion vs. Insertion AUC
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Lower Deletion AUC and higher Insertion AUC indicate more faithful saliency maps.
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={faithSummary}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="explainer" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    color: "#f8fafc",
                  }}
                />
                <Legend />
                <Bar dataKey="deletion_auc" name="Deletion AUC (↓)" fill="#f87171" />
                <Bar dataKey="insertion_auc" name="Insertion AUC (↑)" fill="#38bdf8" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Baseline Model Table */}
      <section className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <h2 className="text-base font-semibold text-slate-100">Baseline Model Performance</h2>
        <table className="mt-3 w-full border-collapse text-left text-xs">
          <caption className="sr-only">
            Baseline classification metrics from outputs/metrics/01_baseline_training.csv
          </caption>
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              <th scope="col" className="py-2 pr-4">Dataset</th>
              <th scope="col" className="py-2 pr-4">Model</th>
              <th scope="col" className="py-2 pr-4">Test AUROC</th>
              <th scope="col" className="py-2 pr-4">Balanced Acc</th>
              <th scope="col" className="py-2 pr-4">F1</th>
              <th scope="col" className="py-2 pr-4">ECE</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70 text-slate-200">
            {data.baseline_training.map((row, idx) => (
              <tr key={idx}>
                <td className="py-2 pr-4 font-medium">{String(row.dataset)}</td>
                <td className="py-2 pr-4">{String(row.model)}</td>
                <td className="py-2 pr-4 font-mono">{Number(row.test_auroc ?? 0).toFixed(3)}</td>
                <td className="py-2 pr-4 font-mono">
                  {Number(row.test_balanced_accuracy ?? 0).toFixed(3)}
                </td>
                <td className="py-2 pr-4 font-mono">{Number(row.test_f1 ?? 0).toFixed(3)}</td>
                <td className="py-2 pr-4 font-mono">{Number(row.test_ece ?? 0).toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
