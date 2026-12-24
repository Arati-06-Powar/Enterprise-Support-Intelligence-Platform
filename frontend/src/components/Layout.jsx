import { NavLink } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

const ADMIN_PANEL_ROLES = new Set(["support_agent", "hr", "admin"]);

export default function Layout({ children }) {
  const { user, logout } = useAuth();
  const role = user?.role || "employee";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" />
          <div>
            <strong>Enterprise Support Intelligence</strong>
            <span className="brand-sub">Agentic RAG &amp; Ticket Governance</span>
          </div>
        </div>

        <nav className="nav-links" aria-label="Main navigation">
          <NavLink to="/chat" className={({ isActive }) => (isActive ? "nav-item active" : "nav-item")}>
            Assistant
          </NavLink>
          <NavLink to="/tickets" className={({ isActive }) => (isActive ? "nav-item active" : "nav-item")}>
            Tickets
          </NavLink>
          {ADMIN_PANEL_ROLES.has(role) && (
            <NavLink to="/admin" className={({ isActive }) => (isActive ? "nav-item active" : "nav-item")}>
              Admin Panel
            </NavLink>
          )}
          {role === "admin" && (
            <NavLink
              to="/evaluation"
              className={({ isActive }) => (isActive ? "nav-item active" : "nav-item")}
            >
              AI Evaluation
            </NavLink>
          )}
        </nav>

        <div className="user-controls">
          <div className="user-meta">
            <span className="user-name">{user?.full_name || user?.email}</span>
            <span className={`role-pill role-${role}`}>{role}</span>
          </div>
          <button type="button" className="btn-secondary" onClick={() => logout(true)}>
            Sign Out
          </button>
        </div>
      </header>

      <main className="main-content">{children}</main>
    </div>
  );
}
