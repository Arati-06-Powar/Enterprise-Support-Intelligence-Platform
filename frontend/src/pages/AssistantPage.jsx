import { useEffect, useState } from "react";
import {
  classifyTicketPreview,
  createTicket,
  getConversation,
  listConversations,
  sendChatMessage,
  submitFeedback
} from "../services/api";

function CitationCards({ citations }) {
  const [expanded, setExpanded] = useState(false);
  if (!citations || citations.length === 0) return null;

  return (
    <div className="citations-box">
      <button
        type="button"
        className="link-btn"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
      >
        {expanded ? "Hide" : "Show"} Sources ({citations.length})
      </button>
      {expanded && (
        <div className="citations-list">
          {citations.map((cite, idx) => (
            <div key={`${cite.chunk_id || idx}-${idx}`} className="citation-card">
              <div className="citation-top">
                <span className="cite-index">[{cite.index ?? idx + 1}]</span>
                <strong>{cite.title || cite.filename || "Policy Document"}</strong>
              </div>
              <div className="citation-meta">
                <span>File: {cite.filename || "N/A"}</span>
                <span>Page: {cite.page ?? cite.page_no ?? "N/A"}</span>
                <span>
                  Score: {typeof cite.score === "number" ? cite.score.toFixed(3) : cite.score ?? "—"}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function AssistantPage() {
  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [feedbackMap, setFeedbackMap] = useState({});

  const [showTicketModal, setShowTicketModal] = useState(false);
  const [ticketTitle, setTicketTitle] = useState("");
  const [ticketDesc, setTicketDesc] = useState("");
  const [ticketPreview, setTicketPreview] = useState(null);
  const [createdTicketCard, setCreatedTicketCard] = useState(null);
  const [ticketBusy, setTicketBusy] = useState(false);

  async function refreshConversations() {
    try {
      const list = await listConversations();
      setConversations(list);
    } catch {
      // Non-fatal sidebar load error; handled silently unless auth triggers 401
    }
  }

  useEffect(() => {
    refreshConversations();
  }, []);

  async function handleSelectConversation(convId) {
    setError("");
    setActiveConvId(convId);
    try {
      const detail = await getConversation(convId);
      const mapped = detail.messages.map((m) => ({
        id: m.id,
        role: m.role,
        content: m.content,
        citations: m.citations || [],
        abstained: Boolean(m.metadata_?.abstained),
        intent: m.metadata_?.intent || null,
        ticket_info: m.metadata_?.ticket_info || null,
        approval_id: m.metadata_?.approval_id || null,
        approval_status: m.metadata_?.approval_status || null
      }));
      setMessages(mapped);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load conversation");
    }
  }

  function handleNewChat() {
    setActiveConvId(null);
    setMessages([]);
    setError("");
  }

  async function handleSend(e) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;

    setError("");
    setSending(true);
    const optimisticUser = { id: `tmp-${Date.now()}`, role: "user", content: trimmed };
    setMessages((prev) => [...prev, optimisticUser]);
    setInput("");

    try {
      const res = await sendChatMessage(trimmed, activeConvId);
      setActiveConvId(res.conversation_id);
      const assistantTurn = {
        id: res.message_id,
        role: "assistant",
        content: res.answer,
        citations: res.citations || [],
        abstained: Boolean(res.abstained),
        intent: res.intent,
        ticket_info: res.ticket_info || null,
        approval_id: res.approval_id || null,
        approval_status: res.approval_status || null
      };
      setMessages((prev) => [...prev, assistantTurn]);
      refreshConversations();
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== optimisticUser.id));
      setInput(trimmed);
      setError(err instanceof Error ? err.message : "Failed to send message");
    } finally {
      setSending(false);
    }
  }

  async function handleFeedback(messageId, rating) {
    if (!messageId || String(messageId).startsWith("tmp-")) return;
    try {
      await submitFeedback({ messageId, rating });
      setFeedbackMap((prev) => ({ ...prev, [messageId]: rating }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not record feedback");
    }
  }

  async function handlePreviewTicket() {
    if (!ticketTitle.trim() && !ticketDesc.trim()) return;
    setTicketBusy(true);
    try {
      const pred = await classifyTicketPreview(`${ticketTitle}. ${ticketDesc}`.trim());
      setTicketPreview(pred);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Classification preview failed");
    } finally {
      setTicketBusy(false);
    }
  }

  async function handleCreateTicketSubmit(e) {
    e.preventDefault();
    setTicketBusy(true);
    setError("");
    try {
      const created = await createTicket(ticketTitle.trim(), ticketDesc.trim());
      setCreatedTicketCard(created);
      setTicketTitle("");
      setTicketDesc("");
      setTicketPreview(null);
      setShowTicketModal(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ticket creation failed");
    } finally {
      setTicketBusy(false);
    }
  }

  return (
    <div className="assistant-layout">
      <aside className="conv-sidebar card">
        <div className="card-header">
          <h2>Conversations</h2>
          <button type="button" className="btn-primary btn-sm" onClick={handleNewChat}>
            + New
          </button>
        </div>
        <div className="conv-list">
          {conversations.length === 0 && <p className="muted small">No prior chats yet.</p>}
          {conversations.map((conv) => (
            <button
              key={conv.id}
              type="button"
              className={`conv-item ${activeConvId === conv.id ? "active" : ""}`}
              onClick={() => handleSelectConversation(conv.id)}
            >
              <span className="conv-title">{conv.title || "Support conversation"}</span>
              <span className="conv-meta">{conv.message_count} msgs</span>
            </button>
          ))}
        </div>
      </aside>

      <section className="chat-pane card">
        <div className="card-header">
          <div>
            <h2>Employee Support Assistant</h2>
            <p className="muted small">
              Grounded answers with citations, ticket creation, and human-approved privileged actions.
            </p>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setShowTicketModal((v) => !v)}
          >
            {showTicketModal ? "Close Ticket Form" : "+ Create Ticket"}
          </button>
        </div>

        {showTicketModal && (
          <form onSubmit={handleCreateTicketSubmit} className="ticket-shortcut-box">
            <h3>Quick Ticket Shortcut</h3>
            <div className="form-row">
              <label className="field">
                <span>Title</span>
                <input
                  value={ticketTitle}
                  onChange={(e) => setTicketTitle(e.target.value)}
                  placeholder="Short summary (e.g., CorpVPN disconnects after MFA)"
                  required
                  minLength={3}
                />
              </label>
            </div>
            <label className="field">
              <span>Description</span>
              <textarea
                rows={3}
                value={ticketDesc}
                onChange={(e) => setTicketDesc(e.target.value)}
                placeholder="Describe symptoms, error codes, or location..."
                required
                minLength={3}
              />
            </label>
            {ticketPreview && (
              <div className="ml-preview">
                <span>
                  ML Prediction: <strong>{ticketPreview.category}</strong> ·{" "}
                  <strong>{ticketPreview.priority}</strong> → team{" "}
                  <strong>{ticketPreview.team}</strong> (conf {(ticketPreview.confidence * 100).toFixed(1)}%)
                </span>
                {ticketPreview.needs_human_review && (
                  <span className="pill-warn">Needs Human Review</span>
                )}
              </div>
            )}
            <div className="action-row">
              <button
                type="button"
                className="btn-secondary"
                disabled={ticketBusy}
                onClick={handlePreviewTicket}
              >
                Preview ML Classification
              </button>
              <button type="submit" className="btn-primary" disabled={ticketBusy}>
                Submit Ticket
              </button>
            </div>
          </form>
        )}

        {createdTicketCard && (
          <div className="ticket-status-card">
            <strong>Ticket Created: {createdTicketCard.title}</strong>
            <div className="citation-meta">
              <span>ID: {createdTicketCard.id.slice(0, 8)}</span>
              <span>Category: {createdTicketCard.category}</span>
              <span>Priority: {createdTicketCard.priority}</span>
              <span>Team: {createdTicketCard.assigned_team}</span>
              <span>Status: {createdTicketCard.status}</span>
            </div>
          </div>
        )}

        {error && (
          <div className="alert error" role="alert">
            {error}
          </div>
        )}

        <div className="chat-stream">
          {messages.length === 0 && (
            <div className="empty-chat">
              <p>Ask an IT or HR policy question, troubleshoot Wi-Fi/VPN, or request a ticket.</p>
              <div className="sample-prompts">
                {[
                  "What is the minimum length for a corporate SSO password?",
                  "Why does CorpVPN hang at Waiting for MFA?",
                  "What is the home office equipment stipend and receipt deadline?"
                ].map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="btn-chip"
                    onClick={() => setInput(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg) => (
            <article key={msg.id} className={`chat-turn turn-${msg.role}`}>
              <div className="turn-header">
                <strong>{msg.role === "user" ? "You" : "Assistant"}</strong>
                {msg.intent && <span className="pill-subtle">{msg.intent}</span>}
              </div>

              {msg.abstained ? (
                <div className="abstain-banner">
                  <strong>Insufficient Verified Evidence:</strong> {msg.content}
                </div>
              ) : (
                <p className="turn-text">{msg.content}</p>
              )}

              {msg.approval_status === "pending" && (
                <div className="approval-banner" role="status">
                  <strong>Human Approval Required:</strong> Workflow paused pending{" "}
                  <code>support_agent</code> or <code>admin</code> decision (Approval ID:{" "}
                  <code>{String(msg.approval_id || "").slice(0, 8)}</code>).
                </div>
              )}

              {msg.ticket_info && (
                <div className="ticket-status-card">
                  <strong>Ticket Recorded: {msg.ticket_info.title || msg.ticket_info.id}</strong>
                  <div className="citation-meta">
                    <span>Category: {msg.ticket_info.category}</span>
                    <span>Priority: {msg.ticket_info.priority}</span>
                    <span>Team: {msg.ticket_info.assigned_team}</span>
                    <span>Status: {msg.ticket_info.status}</span>
                  </div>
                </div>
              )}

              {msg.role === "assistant" && (
                <div className="turn-footer">
                  <CitationCards citations={msg.citations} />
                  <div className="feedback-btns">
                    <button
                      type="button"
                      className={`btn-fb ${feedbackMap[msg.id] === 1 ? "selected-up" : ""}`}
                      onClick={() => handleFeedback(msg.id, 1)}
                      aria-label="Thumbs up"
                    >
                      👍 Helpful
                    </button>
                    <button
                      type="button"
                      className={`btn-fb ${feedbackMap[msg.id] === -1 ? "selected-down" : ""}`}
                      onClick={() => handleFeedback(msg.id, -1)}
                      aria-label="Thumbs down"
                    >
                      👎 Needs work
                    </button>
                  </div>
                </div>
              )}
            </article>
          ))}
        </div>

        <form onSubmit={handleSend} className="chat-composer">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about company policies, VPN/Wi-Fi, or tickets..."
            disabled={sending}
            maxLength={2000}
          />
          <button type="submit" className="btn-primary" disabled={sending || !input.trim()}>
            {sending ? "Thinking..." : "Send"}
          </button>
        </form>
      </section>
    </div>
  );
}
