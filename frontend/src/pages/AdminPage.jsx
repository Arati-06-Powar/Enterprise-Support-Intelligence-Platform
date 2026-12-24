import { useEffect, useState } from "react";
import { useAuth } from "../context/AuthContext";
import {
  decideApproval,
  listApprovals,
  listAuditLogs,
  listDocuments,
  listTickets,
  uploadDocument
} from "../services/api";

export default function AdminPage() {
  const { user } = useAuth();
  const role = user?.role || "employee";

  const canManageDocs = role === "admin" || role === "hr";
  const canReviewApprovals = role === "admin" || role === "support_agent";
  const isAdmin = role === "admin";

  const defaultTab = canManageDocs ? "documents" : "approvals";
  const [tab, setTab] = useState(defaultTab);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Documents state
  const [docs, setDocs] = useState([]);
  const [file, setFile] = useState(null);
  const [department, setDepartment] = useState("it");
  const [accessLevel, setAccessLevel] = useState("public");
  const [docTitle, setDocTitle] = useState("");
  const [docVersion, setDocVersion] = useState("");
  const [uploading, setUploading] = useState(false);

  // Approvals state
  const [approvals, setApprovals] = useState([]);
  const [approvalStatus, setApprovalStatus] = useState("pending");
  const [reasons, setReasons] = useState({});

  // Tickets overview state
  const [tickets, setTickets] = useState([]);

  // Audit logs state
  const [auditData, setAuditData] = useState({ total: 0, limit: 25, offset: 0, items: [] });
  const [auditAction, setAuditAction] = useState("");
  const [auditStatus, setAuditStatus] = useState("");
  const [auditOffset, setAuditOffset] = useState(0);

  async function refreshCurrentTab(activeTab = tab) {
    setError("");
    try {
      if (activeTab === "documents") {
        setDocs(await listDocuments());
      } else if (activeTab === "approvals" && canReviewApprovals) {
        setApprovals(await listApprovals(approvalStatus));
      } else if (activeTab === "tickets" && canReviewApprovals) {
        setTickets(await listTickets(""));
      } else if (activeTab === "audit" && isAdmin) {
        setAuditData(
          await listAuditLogs({
            action: auditAction,
            status: auditStatus,
            limit: 25,
            offset: auditOffset
          })
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load admin data");
    }
  }

  useEffect(() => {
    refreshCurrentTab(tab);
  }, [tab, approvalStatus, auditOffset]);

  async function handleUpload(e) {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError("");
    setNotice("");
    try {
      const res = await uploadDocument({
        file,
        department,
        accessLevel,
        title: docTitle,
        version: docVersion
      });
      setNotice(
        `Upload ${res.status}: ${res.document.filename} (v${res.document.version}, ${res.chunks_created} chunks indexed)`
      );
      setFile(null);
      setDocTitle("");
      setDocVersion("");
      await refreshCurrentTab("documents");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function handleApprovalDecision(approvalId, decision) {
    setError("");
    setNotice("");
    try {
      await decideApproval(approvalId, decision, reasons[approvalId] || "");
      setNotice(`Approval ${approvalId.slice(0, 8)} marked as ${decision}.`);
      await refreshCurrentTab("approvals");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Approval decision failed");
    }
  }

  return (
    <div className="page-grid">
      <div className="card tab-bar">
        {canManageDocs && (
          <button
            type="button"
            className={`tab-btn ${tab === "documents" ? "active" : ""}`}
            onClick={() => setTab("documents")}
          >
            Knowledge Documents
          </button>
        )}
        {canReviewApprovals && (
          <button
            type="button"
            className={`tab-btn ${tab === "approvals" ? "active" : ""}`}
            onClick={() => setTab("approvals")}
          >
            Approvals Queue
          </button>
        )}
        {canReviewApprovals && (
          <button
            type="button"
            className={`tab-btn ${tab === "tickets" ? "active" : ""}`}
            onClick={() => setTab("tickets")}
          >
            Tickets Overview
          </button>
        )}
        {isAdmin && (
          <button
            type="button"
            className={`tab-btn ${tab === "audit" ? "active" : ""}`}
            onClick={() => setTab("audit")}
          >
            Audit Logs
          </button>
        )}
      </div>

      {error && (
        <div className="alert error" role="alert">
          {error}
        </div>
      )}
      {notice && (
        <div className="alert ok" role="status">
          {notice}
        </div>
      )}

      {tab === "documents" && canManageDocs && (
        <section className="card">
          <h2>Upload &amp; Manage Knowledge Documents</h2>
          <form onSubmit={handleUpload} className="upload-grid">
            <label className="field">
              <span>File (PDF, DOCX, TXT)</span>
              <input
                type="file"
                accept=".pdf,.docx,.txt"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
                required
              />
            </label>
            <label className="field">
              <span>Department</span>
              <select value={department} onChange={(e) => setDepartment(e.target.value)}>
                <option value="it">it</option>
                <option value="hr">hr</option>
                <option value="security">security</option>
                <option value="general">general</option>
              </select>
            </label>
            <label className="field">
              <span>Access Level</span>
              <select value={accessLevel} onChange={(e) => setAccessLevel(e.target.value)}>
                <option value="public">public</option>
                <option value="internal">internal</option>
                <option value="hr-restricted">hr-restricted</option>
              </select>
            </label>
            <label className="field">
              <span>Title (optional)</span>
              <input value={docTitle} onChange={(e) => setDocTitle(e.target.value)} />
            </label>
            <label className="field">
              <span>Version (optional)</span>
              <input
                type="number"
                min={1}
                value={docVersion}
                onChange={(e) => setDocVersion(e.target.value)}
              />
            </label>
            <div className="field align-end">
              <button type="submit" className="btn-primary" disabled={uploading || !file}>
                {uploading ? "Ingesting..." : "Upload & Index"}
              </button>
            </div>
          </form>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Title / Filename</th>
                  <th>Department</th>
                  <th>Access Level</th>
                  <th>Version</th>
                  <th>Active</th>
                </tr>
              </thead>
              <tbody>
                {docs.map((d) => (
                  <tr key={d.id}>
                    <td>
                      <strong>{d.title || d.filename}</strong>
                      <div className="muted small">{d.filename}</div>
                    </td>
                    <td>{d.department}</td>
                    <td>
                      <span className={`acl-pill acl-${d.access_level}`}>{d.access_level}</span>
                    </td>
                    <td>v{d.version}</td>
                    <td>{d.is_active ? "Yes" : "Archived"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {tab === "approvals" && canReviewApprovals && (
        <section className="card">
          <div className="card-header">
            <h2>Human-in-the-Loop Approvals Queue</h2>
            <select value={approvalStatus} onChange={(e) => setApprovalStatus(e.target.value)}>
              <option value="pending">Pending</option>
              <option value="approved">Approved</option>
              <option value="rejected">Rejected</option>
              <option value="">All</option>
            </select>
          </div>
          {approvals.length === 0 ? (
            <p className="muted">No approvals in this status.</p>
          ) : (
            <div className="stack-list">
              {approvals.map((ap) => (
                <div key={ap.id} className="approval-item">
                  <div className="card-header">
                    <strong>
                      {ap.action_type} · <code>{ap.id.slice(0, 8)}</code>
                    </strong>
                    <span className="pill-subtle">{ap.status}</span>
                  </div>
                  <p className="small">{ap.action_payload?.question || JSON.stringify(ap.action_payload)}</p>
                  {ap.status === "pending" && (
                    <div className="action-row">
                      <input
                        placeholder="Decision reason (optional)..."
                        value={reasons[ap.id] || ""}
                        onChange={(e) =>
                          setReasons((prev) => ({ ...prev, [ap.id]: e.target.value }))
                        }
                      />
                      <button
                        type="button"
                        className="btn-primary"
                        onClick={() => handleApprovalDecision(ap.id, "approved")}
                      >
                        Approve
                      </button>
                      <button
                        type="button"
                        className="btn-danger"
                        onClick={() => handleApprovalDecision(ap.id, "rejected")}
                      >
                        Reject
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {tab === "tickets" && canReviewApprovals && (
        <section className="card">
          <h2>Tickets Overview ({tickets.length})</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Title</th>
                  <th>Category</th>
                  <th>Priority</th>
                  <th>Team</th>
                  <th>Status</th>
                  <th>Review Flag</th>
                </tr>
              </thead>
              <tbody>
                {tickets.map((t) => (
                  <tr key={t.id}>
                    <td>{t.title}</td>
                    <td>{t.category}</td>
                    <td>{t.priority}</td>
                    <td>{t.assigned_team || "—"}</td>
                    <td>{t.status}</td>
                    <td>{t.needs_human_review ? "Needs Triage" : "Auto-Routed"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {tab === "audit" && isAdmin && (
        <section className="card">
          <div className="card-header">
            <h2>Security Audit Logs ({auditData.total})</h2>
            <div className="action-row">
              <input
                placeholder="Action filter (e.g. auth.login)"
                value={auditAction}
                onChange={(e) => setAuditAction(e.target.value)}
              />
              <input
                placeholder="Status (e.g. success)"
                value={auditStatus}
                onChange={(e) => setAuditStatus(e.target.value)}
              />
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  setAuditOffset(0);
                  refreshCurrentTab("audit");
                }}
              >
                Filter
              </button>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Action</th>
                  <th>Resource</th>
                  <th>Status</th>
                  <th>IP</th>
                  <th>Metadata</th>
                </tr>
              </thead>
              <tbody>
                {auditData.items.map((row) => (
                  <tr key={row.id}>
                    <td className="small">{new Date(row.created_at).toLocaleString()}</td>
                    <td>
                      <code>{row.action}</code>
                    </td>
                    <td className="small">
                      {row.resource_type} {row.resource_id ? `(${row.resource_id})` : ""}
                    </td>
                    <td>{row.status}</td>
                    <td>{row.ip || "—"}</td>
                    <td>
                      <code className="small">{JSON.stringify(row.metadata_)}</code>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="pagination-bar">
            <button
              type="button"
              className="btn-secondary"
              disabled={auditOffset === 0}
              onClick={() => setAuditOffset((o) => Math.max(0, o - 25))}
            >
              Previous
            </button>
            <span className="muted small">
              Showing {auditOffset + 1}–{Math.min(auditOffset + 25, auditData.total)} of {auditData.total}
            </span>
            <button
              type="button"
              className="btn-secondary"
              disabled={auditOffset + 25 >= auditData.total}
              onClick={() => setAuditOffset((o) => o + 25)}
            >
              Next
            </button>
          </div>
        </section>
      )}
    </div>
  );
}
