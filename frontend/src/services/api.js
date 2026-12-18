const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

/**
 * Fetch backend and PostgreSQL/pgvector health status.
 * Parses JSON on both 200 (healthy) and 503 (degraded) responses.
 */
export async function fetchHealth() {
  const response = await fetch(`${API_BASE_URL}/api/health`);
  const data = await response.json();
  return {
    httpStatus: response.status,
    ...data
  };
}
