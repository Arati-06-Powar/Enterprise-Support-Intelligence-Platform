import { useEffect, useState } from "react";
import { fetchHealth } from "./services/api";

export default function App() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  async function loadHealth() {
    setLoading(true);
    setError("");
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setError(err instanceof Error ? err.message : "Failed to reach backend API");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadHealth();
  }, []);

  return (
    <main className="container">
      <header className="header">
        <span className="badge">Phase 1: Foundation</span>
        <h1>Enterprise Support Intelligence Platform</h1>
        <p>Agentic RAG, ticket classification, and knowledge management skeleton.</p>
      </header>

      <section className="card">
        <div className="card-header">
          <h2>System Health</h2>
          <button onClick={loadHealth} disabled={loading}>
            {loading ? "Checking..." : "Refresh"}
          </button>
        </div>

        {error && <p className="status error">Backend Unreachable: {error}</p>}

        {health && (
          <dl className="status-grid">
            <div>
              <dt>API Status</dt>
              <dd className={health.status === "ok" ? "ok" : "error"}>
                {health.status} (HTTP {health.httpStatus})
              </dd>
            </div>
            <div>
              <dt>Environment</dt>
              <dd>{health.environment}</dd>
            </div>
            <div>
              <dt>PostgreSQL</dt>
              <dd className={health.database === "connected" ? "ok" : "error"}>
                {health.database}
              </dd>
            </div>
            <div>
              <dt>pgvector Extension</dt>
              <dd className={health.pgvector_enabled ? "ok" : "error"}>
                {health.pgvector_enabled ? "enabled" : "not enabled"}
              </dd>
            </div>
            <div className="full-width">
              <dt>Detail</dt>
              <dd>{health.detail}</dd>
            </div>
          </dl>
        )}
      </section>
    </main>
  );
}
