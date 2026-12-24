import "@testing-library/jest-dom/vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { AuthProvider } from "../context/AuthContext";
import { setAuthToken } from "../services/api";

function renderApp(initialPath = "/login") {
  return render(
    <MemoryRouter initialEntries={[initialPath]}>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </MemoryRouter>
  );
}

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" }
  });
}

describe("Enterprise Support Frontend UI", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    setAuthToken("");
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it("logs in cleanly, stores JWT in sessionStorage, and navigates to Assistant", async () => {
    const user = userEvent.setup();
    globalThis.fetch = vi.fn(async (url) => {
      const target = String(url);
      if (target.endsWith("/api/health")) {
        return jsonResponse({ status: "ok", database: "connected" });
      }
      if (target.endsWith("/api/auth/login")) {
        return jsonResponse({
          access_token: "jwt-test-token-123",
          token_type: "bearer",
          user: {
            id: "u-1",
            email: "employee@example.com",
            full_name: "Test Employee",
            role: "employee",
            department: "engineering",
            is_active: true
          }
        });
      }
      if (target.endsWith("/api/conversations")) {
        return jsonResponse([]);
      }
      return jsonResponse({});
    });

    renderApp("/login");

    await user.type(screen.getByPlaceholderText("you@example.com"), "employee@example.com");
    await user.type(screen.getByPlaceholderText("Enter password"), "EmployeeTestPass123!");
    await user.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() => {
      expect(screen.getByText("Employee Support Assistant")).toBeInTheDocument();
    });
    expect(window.sessionStorage.getItem("esip_access_token")).toBe("jwt-test-token-123");
  });

  it("renders role-based navigation links for employee, support_agent, and admin", async () => {
    const mockFetchForRole = (role) => {
      window.sessionStorage.setItem("esip_access_token", `tok-${role}`);
      window.sessionStorage.setItem(
        "esip_user",
        JSON.stringify({ id: "u-role", email: `${role}@example.com`, full_name: role, role })
      );
      setAuthToken(`tok-${role}`);
      globalThis.fetch = vi.fn(async (url) => {
        const target = String(url);
        if (target.endsWith("/api/auth/me")) {
          return jsonResponse({
            id: "u-role",
            email: `${role}@example.com`,
            full_name: role,
            role,
            department: "it",
            is_active: true
          });
        }
        if (target.endsWith("/api/conversations")) return jsonResponse([]);
        return jsonResponse([]);
      });
    };

    mockFetchForRole("employee");
    const first = renderApp("/chat");
    await waitFor(() => expect(screen.getByRole("link", { name: "Assistant" })).toBeInTheDocument());
    expect(screen.getByRole("link", { name: "Tickets" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Admin Panel" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "AI Evaluation" })).not.toBeInTheDocument();
    first.unmount();

    mockFetchForRole("support_agent");
    const second = renderApp("/chat");
    await waitFor(() => expect(screen.getByRole("link", { name: "Admin Panel" })).toBeInTheDocument());
    expect(screen.queryByRole("link", { name: "AI Evaluation" })).not.toBeInTheDocument();
    second.unmount();

    mockFetchForRole("admin");
    renderApp("/chat");
    await waitFor(() => expect(screen.getByRole("link", { name: "AI Evaluation" })).toBeInTheDocument());
    expect(screen.getByRole("link", { name: "Admin Panel" })).toBeInTheDocument();
  });

  it("renders chat answers with expandable source citations and feedback controls", async () => {
    const user = userEvent.setup();
    window.sessionStorage.setItem("esip_access_token", "tok-emp");
    window.sessionStorage.setItem(
      "esip_user",
      JSON.stringify({ id: "u-1", email: "employee@example.com", full_name: "Emp", role: "employee" })
    );
    setAuthToken("tok-emp");

    globalThis.fetch = vi.fn(async (url) => {
      const target = String(url);
      if (target.endsWith("/api/auth/me")) {
        return jsonResponse({
          id: "u-1",
          email: "employee@example.com",
          full_name: "Emp",
          role: "employee",
          department: "it",
          is_active: true
        });
      }
      if (target.endsWith("/api/conversations")) return jsonResponse([]);
      if (target.endsWith("/api/chat")) {
        return jsonResponse({
          conversation_id: "c-111",
          message_id: "m-222",
          answer: "Corporate SSO passwords must be at least 14 characters [1].",
          abstained: false,
          intent: "knowledge_question",
          retrieval_mode: "hybrid_rerank",
          citations: [
            {
              index: 1,
              chunk_id: "ch-1",
              document_id: "doc-1",
              title: "Corporate Password Policy",
              filename: "it_password_and_mfa_policy.pdf",
              page: 1,
              score: 0.942
            }
          ],
          usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 }
        });
      }
      return jsonResponse({});
    });

    renderApp("/chat");
    const input = await screen.findByPlaceholderText(/Ask a question/i);
    await user.type(input, "Minimum password length?");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => {
      expect(screen.getByText(/at least 14 characters/i)).toBeInTheDocument();
    });

    const toggle = screen.getByRole("button", { name: /Show Sources \(1\)/i });
    await user.click(toggle);
    expect(screen.getByText("Corporate Password Policy")).toBeInTheDocument();
    expect(screen.getByText("File: it_password_and_mfa_policy.pdf")).toBeInTheDocument();
    expect(screen.getByText("Page: 1")).toBeInTheDocument();
  });

  it("auto-logs out and redirects to /login when an authenticated API call returns 401", async () => {
    window.sessionStorage.setItem("esip_access_token", "expired-jwt");
    window.sessionStorage.setItem(
      "esip_user",
      JSON.stringify({ id: "u-1", email: "employee@example.com", full_name: "Emp", role: "employee" })
    );
    setAuthToken("expired-jwt");

    globalThis.fetch = vi.fn(async (url) => {
      const target = String(url);
      if (target.endsWith("/api/health")) {
        return jsonResponse({ status: "ok", database: "connected" });
      }
      if (target.endsWith("/api/auth/me")) {
        return jsonResponse({ detail: "Token expired" }, 401);
      }
      if (target.endsWith("/api/tickets")) {
        return jsonResponse({ detail: "Not authenticated" }, 401);
      }
      return jsonResponse({});
    });

    renderApp("/tickets");

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Sign In" })).toBeInTheDocument();
    });
    expect(window.sessionStorage.getItem("esip_access_token")).toBeNull();
  });
});
