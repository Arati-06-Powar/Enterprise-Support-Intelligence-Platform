import { useEffect, useState } from "react";
import { useAuth } from "../context/AuthContext";
import { createTicket, getTicketDetail, listTickets, updateTicket } from "../services/api";

export default function TicketsPage() {
  const { user } = useAuth();
  const isAgentOrAdmin = user?.role === "support_agent" || user?.role === "admin";

  const [tickets, setTickets] = useState([]);
  const [statusFilter, setStatusFilter] = useState("");
  const [selectedDetail, setSelectedDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [newTitle, setNewTitle] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [creating, setCreating] = useState(false);

  const [patchStatus, setPatchStatus] = useState("");
  const [patchPriority, setPatchPriority] = useState("");
  const [patchTeam, setPatchTeam] = useState("");
  const [patchComment, setPatchComment] = useState("");
  const [updating, setUpdating] = useState(false);

  async function loadTickets(filterVal = statusFilter) {
    setLoading(true);
    setError("");
    try {
      const rows = await listTickets(filterVal);
      setTickets(rows);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load tickets");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadTickets("");
  }, []);

  async function openDetail(ticketId) {
    setError("");
    try {
      const detail = await getTicketDetail(ticketId);
      setSelectedDetail(detail);
      setPatchStatus(detail.ticket.status);
      setPatchPriority(detail.ticket.priority);
      setPatchTeam(detail.ticket.assigned_team || "");
      setPatchComment("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load ticket detail");
    }
  }

  async function handleCreate(e) {
    e.preventDefault();
    setCreating(true);
    setError("");
    try {
      const created = await createTicket(newTitle.trim(), newDesc.trim());
      setNewTitle("");
      setNewDesc("");
      await loadTickets(statusFilter);
      await openDetail(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create ticket");
    } finally {
      setCreating(false);
    }
  }

  async function handlePatch(e) {
    e.preventDefault();
    if (!selectedDetail) return;
    setUpdating(true);
    setError("");
    try {
      await updateTicket(selectedDetail.ticket.id, {
        status: patchStatus,
        priority: patchPriority,
        assigned_team: patchTeam,
        comment: patchComment || null
      });
      await loadTickets(statusFilter);
      await openDetail(selectedDetail.ticket.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update ticket");
    } finally {
      setUpdating(false);
    }
  }

  return (
    <div className="page-grid">
      <section className="card">
        <div className="card-header">
          <div>
            <h2>{isAgentOrAdmin ? "All Support Tickets" : "My Support Tickets"}</h2>
            <p className="muted small">
              Auto-classified by category &amp; priority ML pipeline with confidence triage.
            </p>
          </div>
          <select
            aria-label="Filter ticket status"
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              loadTickets(e.target.value);
            }}
          >
            <option value="">All Statuses</option>
            <option value="open">Open</option>
            <option value="pending_approval">Pending Approval</option>
            <option value="in_progress">In Progress</option>
            <option value="resolved">Resolved</option>
            <option value="closed">Closed</option>
          </select>
        </div>

        <form onSubmit={handleCreate} className="inline-create-box">
          <input
            value={newTitle}
            onChange={(e) => setNewTitle(e.target.value)}
            placeholder="New ticket title..."
            required
            minLength={3}
          />
          <input
            value={newDesc}
            onChange={(e) => setNewDesc(e.target.value)}
            placeholder="Description..."
            required
            minLength={3}
          />
          <button type="submit" className="btn-primary" disabled={creating}>
            {creating ? "Submitting..." : "Create Ticket"}
          </button>
        </form>

        {error && (
          <div className="alert error" role="alert">
            {error}
          </div>
        )}

        {loading ? (
          <p className="muted">Loading tickets...</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Title</th>
                  <th>Category</th>
                  <th>Priority</th>
                  <th>Team</th>
                  <th>Status</th>
                  <th>Confidence</th>
                </tr>
              </thead>
              <tbody>
                {tickets.length === 0 && (
                  <tr>
                    <td colSpan={6} className="muted">
                      No tickets match the current filter.
                    </td>
                  </tr>
                )}
                {tickets.map((t) => (
                  <tr
                    key={t.id}
                    className={`clickable-row ${
                      selectedDetail?.ticket?.id === t.id ? "row-selected" : ""
                    }`}
                    onClick={() => openDetail(t.id)}
                  >
                    <td>
                      <strong>{t.title}</strong>
                      {t.needs_human_review && <span className="pill-warn ml-2">Review</span>}
                    </td>
                    <td>{t.category}</td>
                    <td>
                      <span className={`prio-pill prio-${t.priority}`}>{t.priority}</span>
                    </td>
                    <td>{t.assigned_team || "—"}</td>
                    <td>{t.status}</td>
                    <td>
                      {typeof t.ml_confidence === "number"
                        ? `${(t.ml_confidence * 100).toFixed(0)}%`
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {selectedDetail && (
        <section className="card">
          <div className="card-header">
            <h2>Ticket Detail: {selectedDetail.ticket.title}</h2>
            <span className="pill-subtle">{selectedDetail.ticket.status}</span>
          </div>
          <p>{selectedDetail.ticket.description}</p>
          <div className="citation-meta">
            <span>ID: {selectedDetail.ticket.id}</span>
            <span>Category: {selectedDetail.ticket.category}</span>
            <span>Priority: {selectedDetail.ticket.priority}</span>
            <span>Team: {selectedDetail.ticket.assigned_team}</span>
          </div>

          {isAgentOrAdmin && (
            <form onSubmit={handlePatch} className="patch-box">
              <h3>Update Ticket (Agent / Admin)</h3>
              <div className="patch-grid">
                <label className="field">
                  <span>Status</span>
                  <select value={patchStatus} onChange={(e) => setPatchStatus(e.target.value)}>
                    <option value="open">open</option>
                    <option value="pending_approval">pending_approval</option>
                    <option value="in_progress">in_progress</option>
                    <option value="resolved">resolved</option>
                    <option value="closed">closed</option>
                  </select>
                </label>
                <label className="field">
                  <span>Priority</span>
                  <select value={patchPriority} onChange={(e) => setPatchPriority(e.target.value)}>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                    <option value="critical">critical</option>
                  </select>
                </label>
                <label className="field">
                  <span>Assigned Team</span>
                  <input value={patchTeam} onChange={(e) => setPatchTeam(e.target.value)} />
                </label>
                <label className="field">
                  <span>Comment</span>
                  <input
                    value={patchComment}
                    onChange={(e) => setPatchComment(e.target.value)}
                    placeholder="Resolution or triage note..."
                  />
                </label>
              </div>
              <button type="submit" className="btn-primary" disabled={updating}>
                {updating ? "Saving..." : "Save Update"}
              </button>
            </form>
          )}

          <h3>Lifecycle Events</h3>
          <ul className="timeline">
            {selectedDetail.events.map((ev) => (
              <li key={ev.id}>
                <strong>{ev.event_type}</strong> ·{" "}
                <span className="muted small">{new Date(ev.created_at).toLocaleString()}</span>
                <pre className="json-mini">{JSON.stringify(ev.payload)}</pre>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
