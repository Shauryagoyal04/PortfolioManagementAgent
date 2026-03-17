import { PortfolioRequest, PortfolioResponse } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function analyzePortfolio(
  params: PortfolioRequest
): Promise<PortfolioResponse> {
  const res = await fetch(`${API_BASE}/api/portfolio`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });

  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: "Server error" }));
    throw new Error(error.detail || "Portfolio analysis failed");
  }

  return res.json();
}
