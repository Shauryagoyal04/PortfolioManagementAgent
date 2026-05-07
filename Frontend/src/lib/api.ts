import { PortfolioRequest, PortfolioResponse, CompareResponse } from "./types";
import { MOCK_COMPARE_RESPONSE } from "./mockData";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const DEMO_MODE = process.env.NEXT_PUBLIC_DEMO_MODE === "true";

export async function analyzePortfolio(
  params: PortfolioRequest
): Promise<PortfolioResponse> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 10 * 60 * 1000);

  try {
    const res = await fetch(`${API_BASE}/api/portfolio`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
      signal: controller.signal,
    });

    if (!res.ok) {
      const error = await res.json().catch(() => ({ detail: "Server error" }));
      throw new Error(error.detail || "Portfolio analysis failed");
    }

    return res.json();
  } catch (err: unknown) {
    if (err instanceof Error && err.name === "AbortError") {
      throw new Error("Request timed out after 10 minutes. The server may be overloaded.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export async function analyzePortfolioClassical(
  params: PortfolioRequest
): Promise<PortfolioResponse> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 10 * 60 * 1000);

  try {
    const res = await fetch(`${API_BASE}/api/portfolio/classical`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
      signal: controller.signal,
    });

    if (!res.ok) {
      const error = await res.json().catch(() => ({ detail: "Server error" }));
      throw new Error(error.detail || "Classical pipeline analysis failed");
    }

    return res.json();
  } catch (err: unknown) {
    if (err instanceof Error && err.name === "AbortError") {
      throw new Error("Request timed out after 10 minutes. The server may be overloaded.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export async function comparePortfolios(
  params: PortfolioRequest
): Promise<CompareResponse> {
  if (DEMO_MODE) {
    await new Promise((r) => setTimeout(r, 1800)); // fake loading feel
    return MOCK_COMPARE_RESPONSE;
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20 * 60 * 1000);

  try {
    const res = await fetch(`${API_BASE}/api/portfolio/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
      signal: controller.signal,
    });

    if (!res.ok) {
      const error = await res.json().catch(() => ({ detail: "Server error" }));
      throw new Error(error.detail || "Pipeline comparison failed");
    }

    return res.json();
  } catch (err: unknown) {
    if (err instanceof Error && err.name === "AbortError") {
      throw new Error("Request timed out after 20 minutes. Both pipelines are running.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}
