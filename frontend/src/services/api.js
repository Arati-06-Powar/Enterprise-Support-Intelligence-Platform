const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

let memoryToken = "";
let unauthorizedHandler = null;

export function setAuthToken(token) {
  memoryToken = token || "";
  if (typeof window !== "undefined" && window.sessionStorage) {
    if (memoryToken) {
      window.sessionStorage.setItem("esip_access_token", memoryToken);
    } else {
      window.sessionStorage.removeItem("esip_access_token");
    }
  }
}

export function getAuthToken() {
  if (memoryToken) return memoryToken;
  if (typeof window !== "undefined" && window.sessionStorage) {
    const stored = window.sessionStorage.getItem("esip_access_token") || "";
    memoryToken = stored;
    return stored;
  }
  return "";
}

export function setUnauthorizedHandler(handler) {
  unauthorizedHandler = handler;
}

export class ApiError extends Error {
  constructor(message, status, payload = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }
}

async function apiRequest(path, options = {}) {
  const { method = "GET", body = null, headers = {}, auth = true, isFormData = false } = options;
  const reqHeaders = { ...headers };

  if (auth) {
    const token = getAuthToken();
    if (token) {
      reqHeaders.Authorization = `Bearer ${token}`;
    }
  }

  if (body !== null && !isFormData && !reqHeaders["Content-Type"]) {
    reqHeaders["Content-Type"] = "application/json";
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    method,
    headers: reqHeaders,
    body: body === null ? null : isFormData ? body : JSON.stringify(body)
  });

  let data = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    data = await response.json();
  } else {
    const text = await response.text();
    data = text ? { detail: text } : null;
  }

  if (response.status === 401 && auth && typeof unauthorizedHandler === "function") {
    unauthorizedHandler();
  }

  if (!response.ok) {
    const detail = (data && data.detail) || `Request failed with HTTP ${response.status}`;
    throw new ApiError(String(detail), response.status, data);
  }

  return data;
}

export async function fetchHealth() {
  const response = await fetch(`${API_BASE_URL}/api/health`);
  const data = await response.json();
  return { httpStatus: response.status, ...data };
}

export function login(email, password) {
  return apiRequest("/api/auth/login", {
    method: "POST",
    body: { email, password },
    auth: false
  });
}

export function fetchMe() {
  return apiRequest("/api/auth/me");
}

export function listConversations() {
  return apiRequest("/api/conversations");
}

export function getConversation(conversationId) {
  return apiRequest(`/api/conversations/${conversationId}`);
}

export function sendChatMessage(message, conversationId = null) {
  const body = conversationId ? { message, conversation_id: conversationId } : { message };
  return apiRequest("/api/chat", { method: "POST", body });
}

export function submitFeedback({ messageId = null, ticketId = null, rating, comment = null }) {
  return apiRequest("/api/feedback", {
    method: "POST",
    body: { message_id: messageId, ticket_id: ticketId, rating, comment }
  });
}

export function listTickets(statusFilter = "") {
  const query = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : "";
  return apiRequest(`/api/tickets${query}`);
}

export function getTicketDetail(ticketId) {
  return apiRequest(`/api/tickets/${ticketId}`);
}

export function createTicket(title, description) {
  return apiRequest("/api/tickets", {
    method: "POST",
    body: { title, description }
  });
}

export function classifyTicketPreview(text) {
  return apiRequest("/api/tickets/classify", {
    method: "POST",
    body: { text }
  });
}

export function updateTicket(ticketId, patch) {
  return apiRequest(`/api/tickets/${ticketId}`, {
    method: "PATCH",
    body: patch
  });
}

export function listDocuments() {
  return apiRequest("/api/documents");
}

export function uploadDocument({ file, department, accessLevel, title, version }) {
  const form = new FormData();
  form.append("file", file);
  form.append("department", department);
  form.append("access_level", accessLevel);
  if (title) form.append("title", title);
  if (version) form.append("version", String(version));
  return apiRequest("/api/documents", {
    method: "POST",
    body: form,
    isFormData: true
  });
}

export function listApprovals(statusFilter = "") {
  const query = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : "";
  return apiRequest(`/api/approvals${query}`);
}

export function decideApproval(approvalId, decision, reason = "") {
  return apiRequest(`/api/approvals/${approvalId}/decision`, {
    method: "POST",
    body: { decision, reason: reason || null }
  });
}

export function listAuditLogs({ action = "", status = "", resourceType = "", limit = 25, offset = 0 } = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (action) params.set("action", action);
  if (status) params.set("status", status);
  if (resourceType) params.set("resource_type", resourceType);
  return apiRequest(`/api/admin/audit?${params.toString()}`);
}

export function fetchAdminMetrics() {
  return apiRequest("/api/admin/metrics");
}

export function fetchSavedExperiments() {
  return apiRequest("/api/admin/experiments");
}
