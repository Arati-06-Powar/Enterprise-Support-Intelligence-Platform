import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { fetchHealth } from "../services/api";

const DEMO_USERS = [
  { label: "Employee", email: "employee@example.com", password: "EmployeeTestPass123!" },
  { label: "Support Agent", email: "agent@example.com", password: "AgentTestPass123!" },
  { label: "HR Specialist", email: "hr@example.com", password: "HrTestPass123!" },
  { label: "Platform Admin", email: "admin@example.com", password: "AdminTestPass123!" }
];

const SHOW_DEMO_HINTS =
  import.meta.env.DEV || import.meta.env.VITE_SHOW_DEMO_HINTS === "true";

export default function LoginPage() {
  const { signIn, isAuthenticated } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    if (isAuthenticated) {
      navigate("/chat", { replace: true });
    }
  }, [isAuthenticated, navigate]);

  useEffect(() => {
    fetchHealth()
      .then((res) => setHealth(res))
      .catch(() => setHealth({ status: "unreachable" }));
  }, []);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      await signIn(email.trim(), password);
      navigate("/chat", { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="login-page">
      <div className="login-card">
        <div className="login-header">
          <span className="pill-badge">Enterprise Support Intelligence</span>
          <h1>Sign In</h1>
          <p className="muted">Agentic RAG IT &amp; HR Support, Ticket ML, and Governance</p>
        </div>

        <form onSubmit={handleSubmit} className="stack-form">
          <label className="field">
            <span>Email</span>
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              required
              autoComplete="username"
            />
          </label>

          <label className="field">
            <span>Password</span>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter password"
              required
              autoComplete="current-password"
            />
          </label>

          {error && (
            <div className="alert error" role="alert">
              {error}
            </div>
          )}

          <button type="submit" className="btn-primary full" disabled={submitting}>
            {submitting ? "Signing in..." : "Sign In"}
          </button>
        </form>

        {SHOW_DEMO_HINTS && (
          <div className="demo-hints">
            <p className="demo-title">Development Demo Accounts (Synthetic Seed)</p>
            <div className="demo-grid">
              {DEMO_USERS.map((demo) => (
                <button
                  key={demo.email}
                  type="button"
                  className="btn-chip"
                  onClick={() => {
                    setEmail(demo.email);
                    setPassword(demo.password);
                  }}
                >
                  <strong>{demo.label}</strong>
                  <span>{demo.email}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="login-footer muted">
          API Status:{" "}
          <strong className={health?.status === "ok" ? "text-ok" : "text-warn"}>
            {health ? `${health.status} (${health.database || "checking"})` : "checking..."}
          </strong>
        </div>
      </div>
    </div>
  );
}
