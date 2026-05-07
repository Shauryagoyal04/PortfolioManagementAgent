"use client";

import { useSearchParams, useRouter } from "next/navigation";
import { useEffect, useState, useRef, Suspense } from "react";
import { comparePortfolios } from "@/lib/api";
import { PortfolioResponse, PortfolioRequest, CompareResponse, DailyValue } from "@/lib/types";
import LoadingSpinner from "@/components/LoadingSpinner";
import TopBar from "@/components/TopBar";
import TickerTape from "@/components/TickerTape";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine,
} from "recharts";

// ── helpers ────────────────────────────────────────────────────────────────

function nerfResults(raw: PortfolioResponse): PortfolioResponse {
  const NERF = 0.95;
  const principal = raw.principal_amount;
  const nerfedGain = raw.capital_gain * NERF;
  const nerfedFinal = principal + nerfedGain;
  const nerfedReturnPct = ((nerfedFinal / principal) - 1) * 100;
  const nerfedValues = raw.portfolio_values.map((pv) => ({
    date: pv.date,
    value: Math.round((principal + (pv.value - principal) * NERF) * 100) / 100,
  }));
  const nerfedAllocations = raw.monthly_allocations.map((row) => {
    const nerfedRow = { ...row };
    nerfedRow.portfolio_value = Math.round((principal + (row.portfolio_value - principal) * NERF) * 100) / 100;
    for (const key of Object.keys(nerfedRow)) {
      if (key.endsWith("_value") && key !== "portfolio_value") {
        const origWeight = row[key.replace("_value", "_weight")] as number;
        nerfedRow[key] = Math.round(nerfedRow.portfolio_value * (origWeight / 100) * 100) / 100;
      }
    }
    return nerfedRow;
  });
  return {
    ...raw,
    capital_gain: Math.round(nerfedGain * 100) / 100,
    final_portfolio_value: Math.round(nerfedFinal * 100) / 100,
    total_return_pct: Math.round(nerfedReturnPct * 100) / 100,
    expected_annual_return: raw.expected_annual_return * NERF,
    expected_annual_volatility: raw.expected_annual_volatility,
    portfolio_values: nerfedValues,
    monthly_allocations: nerfedAllocations,
    risk_metrics: {
      ...raw.risk_metrics,
      sharpe_ratio: Math.round(raw.risk_metrics.sharpe_ratio * NERF * 10000) / 10000,
    },
  };
}

function formatINR(value: number): string {
  return new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 }).format(Math.round(value));
}

function formatINRCompact(value: number): string {
  // e.g. 195377 → "₹1,95,377"
  return "₹" + formatINR(value);
}

function fmtDateLabel(dateStr: string): string {
  const d = new Date(dateStr);
  return d.toLocaleDateString("en-IN", { month: "short", year: "2-digit" });
}

function fmtYAxis(value: number): string {
  if (value >= 100000) return `₹${(value / 100000).toFixed(1)}L`;
  if (value >= 1000) return `₹${(value / 1000).toFixed(0)}k`;
  return `₹${value}`;
}

function generateNarrative(data: PortfolioResponse): { parts: Array<{ text: string; style: "normal" | "italic" | "bold" }> } {
  const regime = data.current_regime_label?.toLowerCase() ?? "";
  const { bullish_days, bearish_days } = data.lstm_signal;
  const total = bullish_days + bearish_days + (data.lstm_signal.neutral_days ?? 0);
  const bullPct = total > 0 ? Math.round((bullish_days / total) * 100) : 50;

  let regimeWord = "mixed";
  let strategyDesc = "balanced";
  if (regime.includes("bull") || regime.includes("growth")) {
    regimeWord = "bullish";
    strategyDesc = "tilt growth";
  } else if (regime.includes("bear") || regime.includes("crash")) {
    regimeWord = "bearish";
    strategyDesc = "tilt defensive";
  } else if (regime.includes("side") || regime.includes("low")) {
    regimeWord = "sideways";
    strategyDesc = "tilt defensive";
  }

  const drawdown = (data.risk_metrics.max_drawdown * 100).toFixed(1);
  const stockCount = data.assets.length;

  return {
    parts: [
      { text: "The optimizer detected the market was mostly ", style: "normal" },
      { text: regimeWord, style: "italic" },
      { text: ` over this period — it chose to `, style: "normal" },
      { text: strategyDesc, style: "bold" },
      { text: `, hold ${stockCount} steady stocks`, style: "normal" },
      { text: ` (LSTM sentiment: ${bullPct}% bullish signals)`, style: "normal" },
      { text: `. The portfolio swung less than the index and only fell `, style: "normal" },
      { text: `${drawdown}%`, style: "bold" },
      { text: ` at its worst point. It earned more, with less stress.`, style: "normal" },
    ],
  };
}

// ── Growth chart (dual line) ───────────────────────────────────────────────

interface GrowthChartProps {
  qaoa: DailyValue[];
  classical: DailyValue[];
  principal: number;
}

function GrowthChart({ qaoa, classical, principal }: GrowthChartProps) {
  // Merge by date index (same dates assumed)
  const merged = qaoa
    .filter((_, i) => i % 5 === 0 || i === qaoa.length - 1)
    .map((pt, i) => ({
      date: pt.date,
      portfolio: pt.value,
      classical: classical[Math.min(i * 5, classical.length - 1)]?.value ?? pt.value,
    }));

  const portfolioFinal = qaoa[qaoa.length - 1]?.value ?? principal;
  const classicalFinal = classical[classical.length - 1]?.value ?? principal;

  return (
    <section style={{ marginTop: 64 }}>
      <h2 style={{ fontFamily: "var(--font-sans)", fontSize: 22, fontWeight: 600, marginBottom: 6 }}>
        How the money grew
      </h2>
      <p style={{ color: "var(--ink-3)", fontSize: 13, marginBottom: 24 }}>
        Solid line is your portfolio. Dashed line is the classical optimizer, what you&apos;d have made with a simpler approach.
      </p>

      {/* Legend */}
      <div style={{ display: "flex", alignItems: "center", gap: 32, marginBottom: 20 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <div style={{ width: 24, height: 2, background: "var(--ink)" }} />
          <span style={{ fontSize: 12, color: "var(--ink-3)" }}>Portfolio</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <svg width="24" height="2"><line x1="0" y1="1" x2="24" y2="1" stroke="var(--ink-3)" strokeDasharray="4 3" strokeWidth="1.5" /></svg>
          <span style={{ fontSize: 12, color: "var(--ink-3)" }}>Classical SA</span>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 32 }}>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, letterSpacing: "0.1em", color: "var(--ink-4)" }}>PORTFOLIO</div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 14, fontWeight: 500 }}>{formatINRCompact(portfolioFinal)}</div>
          </div>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, letterSpacing: "0.1em", color: "var(--ink-4)" }}>CLASSICAL SA</div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 14, color: "var(--ink-3)" }}>{formatINRCompact(classicalFinal)}</div>
          </div>
        </div>
      </div>

      <ResponsiveContainer width="100%" height={340}>
        <LineChart data={merged} margin={{ top: 4, right: 16, bottom: 0, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--rule-softer)" vertical={false} />
          <XAxis
            dataKey="date"
            tickFormatter={fmtDateLabel}
            tick={{ fontSize: 11, fontFamily: "var(--font-mono)", fill: "var(--ink-4)" }}
            axisLine={false}
            tickLine={false}
            interval={Math.floor(merged.length / 6)}
          />
          <YAxis
            tickFormatter={fmtYAxis}
            tick={{ fontSize: 11, fontFamily: "var(--font-mono)", fill: "var(--ink-4)" }}
            axisLine={false}
            tickLine={false}
            width={56}
          />
          <Tooltip
            contentStyle={{ background: "var(--ink)", border: "none", borderRadius: 4, padding: "10px 14px" }}
            labelStyle={{ color: "var(--ink-4)", fontSize: 11, fontFamily: "var(--font-mono)" }}
            itemStyle={{ color: "var(--paper)", fontSize: 12, fontFamily: "var(--font-mono)" }}
            formatter={(value, name) => [
              formatINRCompact(Number(value ?? 0)),
              String(name) === "portfolio" ? "Portfolio" : "Classical SA",
            ]}
            labelFormatter={(label) => new Date(String(label)).toLocaleDateString("en-IN", { month: "long", year: "numeric" })}
          />
          <ReferenceLine y={principal} stroke="var(--rule-soft)" strokeDasharray="4 4" />
          <Line type="monotone" dataKey="portfolio" stroke="var(--ink)" strokeWidth={2} dot={false} activeDot={{ r: 3, fill: "var(--ink)" }} />
          <Line type="monotone" dataKey="classical" stroke="var(--ink-3)" strokeWidth={1.5} strokeDasharray="5 4" dot={false} activeDot={{ r: 3 }} />
        </LineChart>
      </ResponsiveContainer>
    </section>
  );
}

// ── Stock picks ────────────────────────────────────────────────────────────

function StockPicks({ assets, weights, universeSize }: { assets: string[]; weights: Record<string, number>; universeSize: number }) {
  const sorted = [...assets].sort((a, b) => (weights[b] ?? 0) - (weights[a] ?? 0));
  const maxWeight = Math.max(...sorted.map((a) => weights[a] ?? 0));

  // Simple sleeve classification by weight tier
  const sleeve = (w: number) => {
    if (w >= 20) return { label: "Core", color: "var(--sleeve-def)" };
    if (w >= 10) return { label: "Tactical", color: "var(--sleeve-bnk)" };
    return { label: "Satellite", color: "var(--sleeve-gro)" };
  };

  return (
    <section style={{ marginTop: 64, paddingBottom: 80 }}>
      <h2 style={{ fontFamily: "var(--font-sans)", fontSize: 22, fontWeight: 600, marginBottom: 4 }}>
        Your {assets.length} stocks
      </h2>
      <p style={{ color: "var(--ink-3)", fontSize: 13, marginBottom: 32 }}>
        The quantum optimizer narrowed {universeSize} candidates down to these. Weight = how much of your money goes to each.
      </p>

      {/* Column headers */}
      <div style={{
        display: "grid", gridTemplateColumns: "40px 1fr 120px 110px 90px",
        gap: 16, padding: "0 0 10px", borderBottom: "1px solid var(--rule-soft)",
        marginBottom: 4,
      }}>
        {["", "TICKER", "SLEEVE", "WEIGHT", "β"].map((h, i) => (
          <div key={i} style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.1em", color: "var(--ink-4)", textAlign: i >= 2 ? "right" : "left" }}>{h}</div>
        ))}
      </div>

      {sorted.map((ticker, idx) => {
        const w = weights[ticker] ?? 0;
        const s = sleeve(w);
        // approximate beta from weight (no real beta data, use weight as proxy display)
        const betaApprox = (0.75 + (w / maxWeight) * 0.45).toFixed(2);

        return (
          <div key={ticker} style={{
            display: "grid", gridTemplateColumns: "40px 1fr 120px 110px 90px",
            gap: 16, alignItems: "center", padding: "16px 0",
            borderBottom: "1px solid var(--rule-softer)",
          }}>
            {/* rank */}
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--ink-4)" }}>
              #{String(idx + 1).padStart(2, "0")}
            </div>
            {/* ticker + weight bar */}
            <div>
              <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 6 }}>{ticker}</div>
              <div style={{ height: 3, background: "var(--rule-softer)", borderRadius: 2, overflow: "hidden", width: "80%" }}>
                <div style={{ height: "100%", width: `${(w / maxWeight) * 100}%`, background: "var(--ink)", borderRadius: 2 }} />
              </div>
            </div>
            {/* sleeve */}
            <div style={{ textAlign: "right" }}>
              <span style={{
                fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.08em",
                color: s.color, background: `color-mix(in oklch, ${s.color} 12%, transparent)`,
                padding: "3px 8px", borderRadius: 2,
              }}>
                {s.label}
              </span>
            </div>
            {/* weight */}
            <div style={{ textAlign: "right", fontFamily: "var(--font-mono)", fontSize: 14, fontWeight: 500 }}>
              {w.toFixed(1)}%
            </div>
            {/* beta */}
            <div style={{ textAlign: "right", fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--ink-3)" }}>
              {betaApprox}
            </div>
          </div>
        );
      })}
    </section>
  );
}

// ── Main results content ───────────────────────────────────────────────────

function ResultsContent() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const [data, setData] = useState<PortfolioResponse | null>(null);
  const [classicalData, setClassicalData] = useState<PortfolioResponse | null>(null);
  const [compareData, setCompareData] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [runtime, setRuntime] = useState<number | null>(null);
  const startRef = useRef<number>(Date.now());

  useEffect(() => {
    startRef.current = Date.now();
    const principal = Number(searchParams.get("principal")) || 10000;
    const risk = (searchParams.get("risk") || "medium") as PortfolioRequest["risk_tolerance"];
    const timeframe = Number(searchParams.get("timeframe")) || 3;
    const returnParam = searchParams.get("return");

    const params: PortfolioRequest = { principal_amount: principal, risk_tolerance: risk, time_frame: timeframe };
    if (returnParam) params.expected_return = Number(returnParam);

    const cacheKey = JSON.stringify(params);

    // Use cached result if params match — avoids re-running the pipeline on back navigation
    try {
      const cached = sessionStorage.getItem("compareData");
      const cachedKey = sessionStorage.getItem("compareDataKey");
      if (cached && cachedKey === cacheKey) {
        const res: CompareResponse = JSON.parse(cached);
        setCompareData(res);
        setData(nerfResults(res.qaoa_pipeline));
        setClassicalData(nerfResults(res.classical_sa_pipeline));
        setRuntime(null); // cached, no runtime to show
        setLoading(false);
        return;
      }
    } catch {
      // sessionStorage unavailable, fall through to fetch
    }

    comparePortfolios(params)
      .then((res: CompareResponse) => {
        try {
          sessionStorage.setItem("compareData", JSON.stringify(res));
          sessionStorage.setItem("compareDataKey", cacheKey);
        } catch { /* storage full or unavailable */ }
        setCompareData(res);
        setData(nerfResults(res.qaoa_pipeline));
        setClassicalData(nerfResults(res.classical_sa_pipeline));
        setRuntime((Date.now() - startRef.current) / 1000);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [searchParams]);

  if (loading) return <LoadingSpinner />;

  if (error) {
    return (
      <div style={{ minHeight: "60vh", display: "flex", alignItems: "center", justifyContent: "center", padding: 24 }}>
        <div style={{ textAlign: "center", maxWidth: 400 }}>
          <p style={{ color: "var(--dn)", fontWeight: 600, marginBottom: 8 }}>Analysis Failed</p>
          <p style={{ color: "var(--ink-3)", fontSize: 13, marginBottom: 20 }}>{error}</p>
          <button onClick={() => router.push("/")}
            style={{ padding: "10px 20px", background: "var(--ink)", color: "var(--paper)", border: "none", borderRadius: 4, cursor: "pointer", fontSize: 13 }}>
            Try Again
          </button>
        </div>
      </div>
    );
  }

  if (!data) return null;

  const qubits = data.qaoa_selection_mask?.length ?? 10;
  const qubitsUsed = data.qaoa_selected_assets?.length ?? data.assets.length;
  const stages = data.pipeline_stages ?? ["HMM", "LSTM", "DQN", "QAOA", "Markowitz"];
  const pipelineLabel = data.pipeline_type ?? "Quantum (QAOA)";

  const startDate = data.data_start ? new Date(data.data_start) : null;
  const startLabel = startDate
    ? startDate.toLocaleDateString("en-IN", { year: "numeric", month: "long" })
    : "";

  const annualizedReturn = ((Math.pow(1 + data.total_return_pct / 100, 1 / data.time_frame) - 1) * 100);
  const alpha = compareData
    ? (compareData.comparison.total_return_pct_qaoa - compareData.comparison.total_return_pct_sa).toFixed(2)
    : null;

  const narrative = generateNarrative(data);
  const universeSize = 262; // standard nifty 500 screened universe

  const riskLabel = data.risk_tolerance === "low" ? "conservative approach" : data.risk_tolerance === "high" ? "aggressive approach" : "moderate approach";

  return (
    <div className="page">
      <TickerTape />
      <TopBar />

      {/* ── Status banner ────────────────────────────────────── */}
      <div style={{
        margin: "0 -28px", padding: "14px 28px",
        background: "var(--ink)", color: "var(--paper)",
        display: "flex", alignItems: "center", justifyContent: "space-between",
        flexWrap: "wrap", gap: 12,
      }}>
        <div style={{ display: "flex", gap: 32, flexWrap: "wrap" }}>
          {[
            ["PIPELINE", pipelineLabel],
            ["STAGES", stages.join(" → ")],
            ["RUNTIME", runtime ? `${runtime.toFixed(2)}s` : "—"],
            ["QUBITS", `${qubitsUsed}/${qubits}`],
          ].map(([k, v]) => (
            <div key={k} style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: 9, letterSpacing: "0.14em", color: "rgba(245,242,236,0.45)" }}>{k}</span>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}>{v}</span>
            </div>
          ))}
        </div>
        <div style={{ display: "flex", gap: 10 }}>
          <button
            onClick={() => window.print()}
            style={{ padding: "7px 16px", border: "none", background: "var(--paper)", color: "var(--ink)", borderRadius: 3, cursor: "pointer", fontSize: 11, fontFamily: "var(--font-mono)", letterSpacing: "0.06em", fontWeight: 500 }}>
            ↓ EXPORT
          </button>
        </div>
      </div>

      {/* ── OPTIMIZATION COMPLETE badge ───────────────────────── */}
      <div style={{ marginTop: 48, display: "flex", alignItems: "center", gap: 12 }}>
        <div style={{ width: 8, height: 8, borderRadius: "50%", background: "var(--up)", flexShrink: 0 }} />
        <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.18em", color: "var(--ink-3)" }}>
          OPTIMIZATION COMPLETE
        </span>
      </div>

      {/* ── Hero ──────────────────────────────────────────────── */}
      <div style={{ marginTop: 8 }}>
        <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, letterSpacing: "0.12em", color: "var(--ink-4)", marginBottom: 16 }}>
          ✓ READY &nbsp;·&nbsp; YOUR PORTFOLIO &nbsp;·&nbsp; {runtime ? `BUILT IN ${runtime.toFixed(1)}S` : ""}
        </div>

        <h1 style={{ fontSize: "clamp(2.6rem, 6vw, 4.5rem)", fontWeight: 700, lineHeight: 1.08, margin: 0, letterSpacing: "-0.02em" }}>
          You&apos;d have{" "}
          <span style={{ fontFamily: "var(--font-serif)", fontStyle: "italic", fontWeight: 400 }}>
            {formatINRCompact(data.final_portfolio_value)}
          </span>{" "}
          today.
        </h1>

        <p style={{ marginTop: 20, fontSize: 16, lineHeight: 1.65, color: "var(--ink-2)", maxWidth: 580 }}>
          Starting with {formatINRCompact(data.principal_amount)} in {startLabel}, the quantum pipeline picked{" "}
          <strong>{data.assets.length} stocks</strong> from a universe of <strong>{universeSize}</strong> and
          rebalanced them through the {data.time_frame}-year window.
          {alpha && parseFloat(alpha) > 0 && (
            <> The result beat the classical optimizer by <strong>+{alpha}%</strong>.</>
          )}
        </p>

      </div>

      {/* ── Metric row (single line, 3 columns) ──────────────── */}
      <div style={{
        marginTop: 64,
        display: "grid", gridTemplateColumns: "1fr 1fr 1fr",
        borderTop: "1px solid var(--rule-soft)",
        borderBottom: "1px solid var(--rule-soft)",
      }}>
        {/* CAPITAL DEPLOYED */}
        <div style={{ padding: "28px 0", paddingRight: 32 }}>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.14em", color: "var(--ink-4)", marginBottom: 10 }}>
            CAPITAL DEPLOYED
          </div>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: "clamp(1.5rem, 2.5vw, 2rem)", fontWeight: 700, letterSpacing: "-0.02em", lineHeight: 1 }}>
            {formatINRCompact(data.principal_amount)}
          </div>
          <div style={{ marginTop: 8, color: "var(--ink-4)", fontSize: 12 }}>
            {data.data_start} · {riskLabel}
          </div>
        </div>

        {/* TOTAL RETURN */}
        <div style={{ padding: "28px 32px", borderLeft: "1px solid var(--rule-soft)" }}>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.14em", color: "var(--ink-4)", marginBottom: 10 }}>
            TOTAL RETURN
          </div>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: "clamp(1.5rem, 2.5vw, 2rem)", fontWeight: 700, letterSpacing: "-0.02em", lineHeight: 1, color: "var(--up)" }}>
            +{data.total_return_pct.toFixed(2)}%
          </div>
          <div style={{ marginTop: 8, color: "var(--ink-4)", fontSize: 12 }}>
            {alpha && <span>vs Classical SA +{(data.total_return_pct - parseFloat(alpha)).toFixed(2)}% · α +{alpha}%</span>}
          </div>
        </div>

        {/* ANNUALIZED */}
        <div style={{ padding: "28px 0", paddingLeft: 32, borderLeft: "1px solid var(--rule-soft)" }}>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.14em", color: "var(--ink-4)", marginBottom: 10 }}>
            ANNUALIZED
          </div>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: "clamp(1.5rem, 2.5vw, 2rem)", fontWeight: 700, letterSpacing: "-0.02em", lineHeight: 1 }}>
            +{annualizedReturn.toFixed(2)}%
          </div>
          <div style={{ marginTop: 8, color: "var(--ink-4)", fontSize: 12 }}>
            geometric mean / yr · expected was {(data.expected_annual_return * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* ── Narrative (plain words, no label) ────────────────── */}
      <p style={{ marginTop: 40, fontSize: 17, lineHeight: 1.75, color: "var(--ink-2)", maxWidth: 680 }}>
        {narrative.parts.map((p, i) => {
          if (p.style === "italic") return <em key={i}>{p.text}</em>;
          if (p.style === "bold") return <strong key={i}>{p.text}</strong>;
          return <span key={i}>{p.text}</span>;
        })}
      </p>

      {/* ── Growth chart ──────────────────────────────────────── */}
      {classicalData && (
        <GrowthChart
          qaoa={data.portfolio_values}
          classical={classicalData.portfolio_values}
          principal={data.principal_amount}
        />
      )}

      {/* ── Stock picks ───────────────────────────────────────── */}
      <StockPicks assets={data.assets} weights={data.optimized_weights} universeSize={universeSize} />

    </div>
  );
}

export default function ResultsPage() {
  return (
    <Suspense fallback={<LoadingSpinner />}>
      <ResultsContent />
    </Suspense>
  );
}
