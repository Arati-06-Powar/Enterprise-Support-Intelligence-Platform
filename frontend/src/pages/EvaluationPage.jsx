import { useEffect, useState } from "react";
import { fetchAdminMetrics, fetchSavedExperiments } from "../services/api";

function fmtPct(v) {
  return typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—";
}

function fmtNum(v, digits = 4) {
  return typeof v === "number" ? v.toFixed(digits) : "—";
}

export default function EvaluationPage() {
  const [metricsData, setMetricsData] = useState(null);
  const [expData, setExpData] = useState(null);
  const [expTab, setExpTab] = useState("retrieval_modes");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([fetchAdminMetrics(), fetchSavedExperiments()])
      .then(([m, e]) => {
        setMetricsData(m);
        setExpData(e);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load evaluation data"))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="card">Loading AI evaluation dashboard...</div>;
  if (error) return <div className="alert error">{error}</div>;

  const sc = metricsData?.system_counts || {};
  const latest = metricsData?.latest_test_run?.metrics || expData?.frozen_test_summary || {};
  const targets = latest.target_checks || [];
  const perCat = latest.per_category_retrieval || {};
  const activeRows = expData?.[expTab] || [];

  return (
    <div className="page-grid">
      <div className="honesty-banner card" role="note">
        <strong>Measurement Caveats (Synthetic &amp; Budgeted Evaluation):</strong>{" "}
        <span>
          All knowledge documents, tickets, and 220 eval cases are <strong>synthetic</strong>; Ragas
          faithfulness/relevancy were judged on a <strong>12-case stratified sample</strong> (
          <code>openai/gpt-oss-120b</code> judge, <code>openai/gpt-oss-20b</code> generator); frozen TEST
          E2E latency reflects <strong>partly cache-replayed</strong> LLM completions alongside live
          PostgreSQL + cross-encoder retrieval.
        </span>
      </div>

      <section className="card">
        <div className="card-header">
          <div>
            <h2>Frozen TEST Scorecard vs Targets</h2>
            <p className="muted small">
              Run: <code>{metricsData?.latest_test_run?.run_name || "final_frozen_test_v1"}</code> · MLflow ID:{" "}
              <code>{metricsData?.latest_test_run?.mlflow_run_id || expData?.frozen_test_summary?.mlflow_run_id || "—"}</code>
            </p>
          </div>
          <span className="pill-subtle">
            Config: {expData?.selected_config?.retrieval_mode || "hybrid_rerank"} /{" "}
            {expData?.selected_config?.rag_prompt_variant || "v3_structured_citations"}
          </span>
        </div>

        <div className="kpi-grid">
          {targets.map((t) => (
            <div key={t.metric} className={`kpi-card ${t.passed ? "kpi-pass" : "kpi-fail"}`}>
              <div className="kpi-top">
                <span className="muted small">{t.metric}</span>
                <span className={`badge-status ${t.passed ? "pass" : "fail"}`}>
                  {t.passed ? "PASS" : "FAIL"}
                </span>
              </div>
              <strong className="kpi-val">
                {t.metric.includes("Latency")
                  ? `${fmtNum(t.actual, 1)} ms`
                  : t.metric.includes("Count")
                  ? String(t.actual ?? 0)
                  : fmtPct(t.actual)}
              </strong>
              <span className="muted small">Target: {t.target}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <h2>Live Operational Counters</h2>
        <div className="kpi-grid">
          <div className="kpi-card">
            <span className="muted small">Total Chats</span>
            <strong className="kpi-val">{sc.total_chats ?? 0}</strong>
          </div>
          <div className="kpi-card">
            <span className="muted small">Live Abstention Rate</span>
            <strong className="kpi-val">{fmtPct(sc.live_abstention_rate)}</strong>
          </div>
          <div className="kpi-card">
            <span className="muted small">Live Retrieval P95 Latency</span>
            <strong className="kpi-val">
              {sc.live_p95_retrieval_ms != null ? `${sc.live_p95_retrieval_ms} ms` : "—"}
            </strong>
          </div>
          <div className="kpi-card">
            <span className="muted small">Feedback Positive Ratio</span>
            <strong className="kpi-val">
              {sc.feedback_positive_ratio != null
                ? `${fmtPct(sc.feedback_positive_ratio)} (+${sc.feedback_positive}/-${sc.feedback_negative})`
                : "No ratings yet"}
            </strong>
          </div>
          <div className="kpi-card">
            <span className="muted small">Active Docs / Chunks</span>
            <strong className="kpi-val">
              {sc.active_documents ?? 0} / {sc.indexed_chunks ?? 0}
            </strong>
          </div>
          <div className="kpi-card">
            <span className="muted small">Ticket Category / Priority F1</span>
            <strong className="kpi-val">
              {fmtPct(latest.ticket_category_macro_f1)} / {fmtPct(latest.ticket_priority_macro_f1)}
            </strong>
          </div>
        </div>
      </section>

      <section className="card">
        <h2>Retrieval Recall@5 &amp; MRR by Category (Frozen TEST)</h2>
        <div className="bar-chart-list">
          {Object.entries(perCat).map(([cat, stats]) => (
            <div key={cat} className="bar-row">
              <div className="bar-label">
                <strong>{cat}</strong>
                <span className="muted small">n={stats.count}</span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{ width: `${Math.round((stats.recall_at_5 || 0) * 100)}%` }}
                />
              </div>
              <span className="bar-num">
                R@5 {fmtPct(stats.recall_at_5)} · MRR {fmtNum(stats.mrr, 3)}
              </span>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Saved Experiment Results (Precomputed CSVs)</h2>
          <div className="action-row">
            {[
              ["retrieval_modes", "Exp A: Retrieval/FTS"],
              ["chunking_sweep", "Exp B: Chunking"],
              ["embedding_models", "Exp C: Embeddings"],
              ["prompt_variants", "Exp D: Prompts"],
              ["threshold_sweep", "Exp E: Thresholds"],
              ["ticket_classification", "Ticket ML Comparison"]
            ].map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={`tab-btn ${expTab === key ? "active" : ""}`}
                onClick={() => setExpTab(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {activeRows.length === 0 ? (
          <p className="muted">No saved rows found for this experiment.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  {Object.keys(activeRows[0]).map((col) => (
                    <th key={col}>{col}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {activeRows.map((row, idx) => (
                  <tr key={idx}>
                    {Object.values(row).map((val, cIdx) => (
                      <td key={cIdx}>{val === null ? "—" : String(val)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
