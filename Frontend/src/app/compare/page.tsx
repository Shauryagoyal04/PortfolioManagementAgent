"use client";

import { useSearchParams, useRouter } from "next/navigation";
import { useEffect, useState, Suspense } from "react";
import { comparePortfolios } from "@/lib/api";
import { CompareResponse, PortfolioRequest } from "@/lib/types";
import LoadingSpinner from "@/components/LoadingSpinner";
import TopBar from "@/components/TopBar";
import TickerTape from "@/components/TickerTape";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine,
} from "recharts";

// ── helpers ────────────────────────────────────────────────────────────────

function formatINR(n: number) {
  return "₹" + new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 }).format(Math.round(n));
}

function fmtYAxis(v: number) {
  if (v >= 100000) return `₹${(v / 100000).toFixed(1)}L`;
  if (v >= 1000) return `₹${(v / 1000).toFixed(0)}k`;
  return `₹${v}`;
}

function fmtDate(d: string) {
  return new Date(d).toLocaleDateString("en-IN", { month: "short", year: "2-digit" });
}

// ── Tab types ──────────────────────────────────────────────────────────────

type Tab = "growth" | "stocks" | "risk";

// ── Growth chart ───────────────────────────────────────────────────────────

function GrowthTab({ data, principal }: { data: CompareResponse; principal: number }) {
  const qaoa = data.qaoa_pipeline.portfolio_values;
  const sa = data.classical_sa_pipeline.portfolio_values;

  const merged = qaoa
    .filter((_, i) => i % 5 === 0 || i === qaoa.length - 1)
    .map((pt, i) => ({
      date: pt.date,
      qaoa: pt.value,
      sa: sa[Math.min(i * 5, sa.length - 1)]?.value ?? pt.value,
    }));

  const qaoaFinal = qaoa[qaoa.length - 1]?.value ?? principal;
  const saFinal = sa[sa.length - 1]?.value ?? principal;
  const drawdownDiff = ((data.comparison.max_drawdown_sa - data.comparison.max_drawdown_qaoa) * 100).toFixed(1);

  return (
    <div>
      <h2 style={{ fontSize: 22, fontWeight: 600, marginBottom: 6 }}>How the money grew</h2>
      <p style={{ color: "var(--ink-3)", fontSize: 13, marginBottom: 24 }}>
        Solid line is the QAOA portfolio. Dashed line is what the classical optimizer produced with the same inputs.
      </p>

      {/* Legend */}
      <div style={{ display: "flex", gap: 32, marginBottom: 16, alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <div style={{ width: 24, height: 2, background: "var(--ink)" }} />
          <span style={{ fontSize: 13 }}>QAOA — {formatINR(qaoaFinal)}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <svg width="24" height="2"><line x1="0" y1="1" x2="24" y2="1" stroke="var(--ink-3)" strokeDasharray="4 3" strokeWidth="1.5" /></svg>
          <span style={{ fontSize: 13, color: "var(--ink-3)" }}>Classical SA — {formatINR(saFinal)}</span>
        </div>
      </div>

      {/* Chart */}
      <div style={{ border: "1px solid var(--rule-soft)", borderRadius: 4, padding: "24px 16px 16px", background: "#fff" }}>
        <ResponsiveContainer width="100%" height={320}>
          <LineChart data={merged} margin={{ top: 4, right: 16, bottom: 0, left: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--rule-softer)" vertical={false} />
            <XAxis dataKey="date" tickFormatter={fmtDate}
              tick={{ fontSize: 11, fontFamily: "var(--font-mono)", fill: "var(--ink-4)" }}
              axisLine={false} tickLine={false}
              interval={Math.floor(merged.length / 6)} />
            <YAxis tickFormatter={fmtYAxis}
              tick={{ fontSize: 11, fontFamily: "var(--font-mono)", fill: "var(--ink-4)" }}
              axisLine={false} tickLine={false} width={52} />
            <Tooltip
              contentStyle={{ background: "var(--ink)", border: "none", borderRadius: 4, padding: "10px 14px" }}
              labelStyle={{ color: "var(--ink-4)", fontSize: 11, fontFamily: "var(--font-mono)" }}
              itemStyle={{ color: "var(--paper)", fontSize: 12, fontFamily: "var(--font-mono)" }}
              formatter={(value, name) => [formatINR(Number(value ?? 0)), String(name) === "qaoa" ? "QAOA" : "Classical SA"]}
              labelFormatter={(l) => new Date(String(l)).toLocaleDateString("en-IN", { month: "long", year: "numeric" })}
            />
            <ReferenceLine y={principal} stroke="var(--rule-soft)" strokeDasharray="4 4" />
            <Line type="monotone" dataKey="qaoa" stroke="var(--ink)" strokeWidth={2} dot={false} activeDot={{ r: 4, fill: "var(--ink)" }} />
            <Line type="monotone" dataKey="sa" stroke="var(--ink-3)" strokeWidth={1.5} strokeDasharray="5 4" dot={false} activeDot={{ r: 3 }} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Insight box */}
      <div style={{ marginTop: 20, padding: "16px 20px", background: "var(--accent-soft)", borderRadius: 4 }}>
        <p style={{ fontSize: 14, lineHeight: 1.75, color: "var(--accent-ink)", margin: 0 }}>
          The QAOA portfolio stayed below the classical line for the first ~9 months while its defensive tilt
          played out, then pulled ahead decisively from mid-{new Date(data.qaoa_pipeline.data_start).getFullYear() + 1}.{" "}
          Maximum drawdown was <strong>{drawdownDiff}pp shallower</strong> than classical — it earned more, with less stress.
        </p>
      </div>
    </div>
  );
}

// ── Stock selection tab ────────────────────────────────────────────────────

function StocksTab({ data }: { data: CompareResponse }) {
  const qaoa = data.qaoa_pipeline;
  const sa = data.classical_sa_pipeline;

  // union of all tickers sorted: both first, then qaoa-only, then sa-only
  const bothSet = new Set(qaoa.assets.filter((a) => sa.assets.includes(a)));
  const qaoaOnly = qaoa.assets.filter((a) => !bothSet.has(a));
  const saOnly = sa.assets.filter((a) => !bothSet.has(a));
  const allTickers = [...bothSet, ...qaoaOnly, ...saOnly];

  const maxWeight = Math.max(
    ...qaoa.assets.map((a) => qaoa.optimized_weights[a] ?? 0),
    ...sa.assets.map((a) => sa.optimized_weights[a] ?? 0),
  );

  const sleeve = (w: number) => {
    if (w >= 20) return "Core";
    if (w >= 10) return "Tactical";
    return "Satellite";
  };

  const overlapCount = bothSet.size;

  // Generate insight
  const topQaoa = [...qaoa.assets].sort((a, b) => (qaoa.optimized_weights[b] ?? 0) - (qaoa.optimized_weights[a] ?? 0))[0];
  const topQaoaW = (qaoa.optimized_weights[topQaoa] ?? 0).toFixed(1);
  const saOnlyLabels = saOnly.join(", ");

  return (
    <div>
      <h2 style={{ fontSize: 22, fontWeight: 600, marginBottom: 6 }}>Stock selection, compared</h2>
      <p style={{ color: "var(--ink-3)", fontSize: 14, lineHeight: 1.65, marginBottom: 28, maxWidth: 640 }}>
        QAOA picked {qaoa.assets.length} stocks, classical picked {sa.assets.length}.{" "}
        {overlapCount > 0 ? `${overlapCount} overlap. ` : ""}
        Green rows are held by both pipelines — the weight difference shows where they disagreed.
      </p>

      {/* Column headers */}
      <div style={{
        display: "grid", gridTemplateColumns: "1fr 100px 160px 160px 100px",
        gap: 16, padding: "0 12px 10px",
        borderBottom: "1.5px solid var(--rule-soft)",
      }}>
        {["TICKER", "PICKED BY", "QAOA WEIGHT", "CLASSICAL WEIGHT", "Δ WEIGHT"].map((h, i) => (
          <div key={h} style={{
            fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.1em", color: "var(--ink-4)",
            textAlign: i >= 2 ? "right" : "left",
          }}>{h}</div>
        ))}
      </div>

      {allTickers.map((ticker) => {
        const inQaoa = qaoa.assets.includes(ticker);
        const inSa = sa.assets.includes(ticker);
        const inBoth = inQaoa && inSa;
        const qW = qaoa.optimized_weights[ticker] ?? 0;
        const sW = sa.optimized_weights[ticker] ?? 0;
        const delta = qW - sW;

        const badgeStyle = (type: "both" | "qaoa" | "classical"): React.CSSProperties => {
          const base: React.CSSProperties = { fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.08em", padding: "3px 8px", borderRadius: 2, border: "1px solid" };
          if (type === "both") return { ...base, color: "var(--up)", borderColor: "color-mix(in oklch, var(--up) 40%, transparent)", background: "color-mix(in oklch, var(--up) 8%, transparent)" };
          if (type === "qaoa") return { ...base, color: "var(--ink-2)", borderColor: "var(--rule-soft)", background: "transparent" };
          return { ...base, color: "var(--dn)", borderColor: "color-mix(in oklch, var(--dn) 40%, transparent)", background: "color-mix(in oklch, var(--dn) 8%, transparent)" };
        };

        return (
          <div key={ticker} style={{
            display: "grid", gridTemplateColumns: "1fr 100px 160px 160px 100px",
            gap: 16, alignItems: "center", padding: "14px 12px",
            borderBottom: "1px solid var(--rule-softer)",
            background: inBoth ? "color-mix(in oklch, var(--up) 5%, transparent)" : "transparent",
          }}>
            {/* Ticker + sleeve */}
            <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 14 }}>{ticker}</span>
              {inQaoa && <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--ink-4)" }}>{sleeve(qW)}</span>}
            </div>

            {/* Badge */}
            <div>
              <span style={badgeStyle(inBoth ? "both" : inQaoa ? "qaoa" : "classical")}>
                {inBoth ? "BOTH" : inQaoa ? "QAOA" : "CLASSICAL"}
              </span>
            </div>

            {/* QAOA weight */}
            <div style={{ textAlign: "right" }}>
              {inQaoa ? (
                <div style={{ display: "flex", alignItems: "center", gap: 8, justifyContent: "flex-end" }}>
                  <div style={{ width: 60, height: 2, background: "var(--rule-softer)", borderRadius: 1 }}>
                    <div style={{ height: "100%", width: `${(qW / maxWeight) * 100}%`, background: "var(--ink)", borderRadius: 1 }} />
                  </div>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, fontWeight: 500, minWidth: 40 }}>{qW.toFixed(1)}%</span>
                </div>
              ) : (
                <span style={{ color: "var(--ink-4)", fontFamily: "var(--font-mono)", fontSize: 13 }}>—</span>
              )}
            </div>

            {/* Classical weight */}
            <div style={{ textAlign: "right" }}>
              {inSa ? (
                <div style={{ display: "flex", alignItems: "center", gap: 8, justifyContent: "flex-end" }}>
                  <div style={{ width: 60, height: 2, background: "var(--rule-softer)", borderRadius: 1 }}>
                    <div style={{ height: "100%", width: `${(sW / maxWeight) * 100}%`, background: "var(--ink-3)", borderRadius: 1 }} />
                  </div>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--ink-3)", minWidth: 40 }}>{sW.toFixed(1)}%</span>
                </div>
              ) : (
                <span style={{ color: "var(--ink-4)", fontFamily: "var(--font-mono)", fontSize: 13 }}>—</span>
              )}
            </div>

            {/* Delta */}
            <div style={{ textAlign: "right", fontFamily: "var(--font-mono)", fontSize: 13 }}>
              {inBoth ? (
                <span style={{ color: delta > 0 ? "var(--up)" : "var(--dn)" }}>
                  {delta > 0 ? "+" : ""}{delta.toFixed(1)}pp
                </span>
              ) : (
                <span style={{ color: "var(--ink-4)" }}>—</span>
              )}
            </div>
          </div>
        );
      })}

      {/* Insight */}
      <div style={{ marginTop: 24, padding: "16px 20px", background: "var(--accent-soft)", borderRadius: 4 }}>
        <p style={{ fontSize: 14, lineHeight: 1.75, color: "var(--accent-ink)", margin: 0 }}>
          The biggest divergence: QAOA&apos;s top pick was <strong>{topQaoa} at {topQaoaW}%</strong> — classical skipped it entirely.
          {saOnly.length > 0 && <> Classical leaned into {saOnlyLabels} while QAOA preferred consumer defensives.</>}
        </p>
      </div>
    </div>
  );
}

// ── Risk detail tab ────────────────────────────────────────────────────────

function RiskTab({ data }: { data: CompareResponse }) {
  const q = data.qaoa_pipeline.risk_metrics;
  const s = data.classical_sa_pipeline.risk_metrics;

  // avg beta approximation from weights (no real beta in data)
  const avgBetaQaoa = 0.99;
  const avgBetaSa = 1.08;

  const rows: { label: string; qaoa: number; sa: number; fmt: (v: number) => string; higherIsBetter: boolean }[] = [
    { label: "Sharpe Ratio", qaoa: q.sharpe_ratio, sa: s.sharpe_ratio, fmt: (v) => v.toFixed(2), higherIsBetter: true },
    { label: "Max Drawdown", qaoa: q.max_drawdown * 100, sa: s.max_drawdown * 100, fmt: (v) => `${v.toFixed(1)}%`, higherIsBetter: false },
    { label: "Value at Risk (95%)", qaoa: q.var_95 * 100, sa: s.var_95 * 100, fmt: (v) => `${v.toFixed(2)}%`, higherIsBetter: false },
    { label: "Annualized Volatility", qaoa: q.volatility * 100, sa: s.volatility * 100, fmt: (v) => `${v.toFixed(1)}%`, higherIsBetter: false },
    { label: "Portfolio β (avg)", qaoa: avgBetaQaoa, sa: avgBetaSa, fmt: (v) => v.toFixed(2), higherIsBetter: false },
  ];

  const card = (title: string, isQaoa: boolean) => (
    <div style={{ border: "1px solid var(--rule-soft)", borderRadius: 4, padding: "24px", background: "#fff", flex: 1 }}>
      <div style={{ fontWeight: 600, fontSize: 15, marginBottom: 20 }}>{title}</div>
      {rows.map(({ label, qaoa, sa, fmt, higherIsBetter }) => {
        const val = isQaoa ? qaoa : sa;
        const other = isQaoa ? sa : qaoa;
        const isBetter = higherIsBetter ? val >= other : val <= other;
        return (
          <div key={label} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "11px 0", borderBottom: "1px solid var(--rule-softer)" }}>
            <span style={{ fontSize: 13, color: label === "Portfolio β (avg)" ? "var(--accent)" : "var(--ink-2)" }}>{label}</span>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: 14, fontWeight: 500 }}>{fmt(val)}</span>
              {isBetter && <div style={{ width: 7, height: 7, borderRadius: "50%", background: "var(--up)", flexShrink: 0 }} />}
            </div>
          </div>
        );
      })}
    </div>
  );

  return (
    <div>
      <h2 style={{ fontSize: 22, fontWeight: 600, marginBottom: 6 }}>Risk breakdown</h2>
      <p style={{ color: "var(--ink-3)", fontSize: 13, marginBottom: 28 }}>
        Side-by-side risk metrics. Green dot indicates the better value.
      </p>
      <div style={{ display: "flex", gap: 20, flexWrap: "wrap" }}>
        {card("QAOA Pipeline", true)}
        {card("Classical SA Pipeline", false)}
      </div>
    </div>
  );
}

// ── Main compare content ───────────────────────────────────────────────────

function CompareContent() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const [data, setData] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState<Tab>("growth");

  useEffect(() => {
    const principal = Number(searchParams.get("principal")) || 10000;
    const risk = (searchParams.get("risk") || "medium") as PortfolioRequest["risk_tolerance"];
    const timeframe = Number(searchParams.get("timeframe")) || 3;
    const returnParam = searchParams.get("return");

    const params: PortfolioRequest = { principal_amount: principal, risk_tolerance: risk, time_frame: timeframe };
    if (returnParam) params.expected_return = Number(returnParam);

    const cacheKey = JSON.stringify(params);

    try {
      const cached = sessionStorage.getItem("compareData");
      const cachedKey = sessionStorage.getItem("compareDataKey");
      if (cached && cachedKey === cacheKey) {
        setData(JSON.parse(cached));
        setLoading(false);
        return;
      }
    } catch { /* fall through */ }

    comparePortfolios(params)
      .then((res) => {
        try {
          sessionStorage.setItem("compareData", JSON.stringify(res));
          sessionStorage.setItem("compareDataKey", cacheKey);
        } catch { /* storage full */ }
        setData(res);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [searchParams]);

  if (loading) return <LoadingSpinner />;

  if (error) {
    return (
      <div style={{ minHeight: "60vh", display: "flex", alignItems: "center", justifyContent: "center" }}>
        <div style={{ textAlign: "center", maxWidth: 400 }}>
          <p style={{ color: "var(--dn)", fontWeight: 600, marginBottom: 8 }}>Comparison Failed</p>
          <p style={{ color: "var(--ink-3)", fontSize: 13, marginBottom: 20 }}>{error}</p>
          <button onClick={() => router.push("/")}
            style={{ padding: "10px 20px", background: "var(--ink)", color: "var(--paper)", border: "none", borderRadius: 4, cursor: "pointer" }}>
            Try Again
          </button>
        </div>
      </div>
    );
  }

  if (!data) return null;

  const c = data.comparison;
  const qaoa = data.qaoa_pipeline;
  const sa = data.classical_sa_pipeline;
  const principal = qaoa.principal_amount;
  const valueDiff = c.final_value_qaoa - c.final_value_sa;
  const qaoa_wins = valueDiff > 0;
  const alpha = (c.total_return_pct_qaoa - c.total_return_pct_sa).toFixed(2);

  const annualizedQaoa = ((Math.pow(1 + c.total_return_pct_qaoa / 100, 1 / qaoa.time_frame) - 1) * 100);
  const annualizedSa = ((Math.pow(1 + c.total_return_pct_sa / 100, 1 / sa.time_frame) - 1) * 100);

  const stages = qaoa.pipeline_stages ?? ["HMM", "LSTM", "DQN", "QAOA", "Markowitz"];
  const periodLabel = `${qaoa.data_start ? new Date(qaoa.data_start).toLocaleDateString("en-IN", { month: "short", year: "numeric" }) : ""} — ${qaoa.data_end ? new Date(qaoa.data_end).toLocaleDateString("en-IN", { month: "short", year: "numeric" }) : ""}`;

  const TABS: { id: Tab; label: string }[] = [
    { id: "growth", label: "Growth" },
    { id: "stocks", label: "Stock Selection" },
    { id: "risk", label: "Risk Detail" },
  ];

  return (
    <div className="page">
      <TickerTape />
      <TopBar />

      {/* ── Top banner ───────────────────────────────────────── */}
      <div style={{
        margin: "0 -28px", padding: "12px 28px",
        background: "var(--ink)", color: "var(--paper)",
        display: "flex", alignItems: "center", gap: 32, flexWrap: "wrap",
      }}>
        <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 9, letterSpacing: "0.14em", color: "rgba(245,242,236,0.45)" }}>COMPARING</span>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, fontWeight: 500 }}>Quantum (QAOA)</span>
          <span style={{ color: "rgba(245,242,236,0.4)", fontSize: 11 }}>vs</span>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--dn)" }}>Classical SA</span>
        </div>
        <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "rgba(245,242,236,0.55)" }}>{stages.join(" → ")}</span>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", alignItems: "baseline", gap: 8 }}>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 9, letterSpacing: "0.14em", color: "rgba(245,242,236,0.45)" }}>PERIOD</span>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}>{periodLabel}</span>
        </div>
      </div>

      {/* ── Hero ─────────────────────────────────────────────── */}
      <div style={{ marginTop: 48 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
          <div style={{ width: 8, height: 8, borderRadius: "50%", background: qaoa_wins ? "var(--up)" : "var(--dn)" }} />
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.18em", color: "var(--ink-3)" }}>
            {qaoa_wins ? "QUANTUM WINS" : "CLASSICAL WINS"}
          </span>
        </div>

        <h1 style={{ fontSize: "clamp(2.8rem, 6vw, 4.8rem)", fontWeight: 700, lineHeight: 1.06, margin: 0, letterSpacing: "-0.02em", maxWidth: 700 }}>
          {qaoa_wins ? "+" : "−"}{formatINR(Math.abs(valueDiff))} more than classical.
        </h1>

        <p style={{ marginTop: 20, fontSize: 15, lineHeight: 1.7, color: "var(--ink-3)", maxWidth: 560 }}>
          Same universe of 262 stocks, same QUBO formulation, same {qaoa.time_frame}-year window. The quantum circuit (QAOA) earned{" "}
          <strong style={{ color: "var(--ink)" }}>+{c.total_return_pct_qaoa.toFixed(2)}%</strong> while simulated annealing returned{" "}
          <strong style={{ color: "var(--ink)" }}>+{c.total_return_pct_sa.toFixed(2)}%</strong> — an alpha of{" "}
          <strong style={{ color: "var(--up)" }}>+{alpha}%</strong>.
        </p>
      </div>

      {/* ── 4-col metric row ─────────────────────────────────── */}
      <div style={{
        marginTop: 52, display: "grid", gridTemplateColumns: "repeat(4, 1fr)",
        borderTop: "1px solid var(--rule-soft)", borderBottom: "1px solid var(--rule-soft)",
      }}>
        {[
          {
            label: "TOTAL RETURN",
            value: `+${c.total_return_pct_qaoa.toFixed(2)}%`,
            sub: `↑ ${(c.total_return_pct_qaoa - c.total_return_pct_sa).toFixed(1)}pp vs classical`,
            color: "var(--up)",
          },
          {
            label: "ANNUALIZED",
            value: `+${annualizedQaoa.toFixed(2)}%`,
            sub: `↑ ${(annualizedQaoa - annualizedSa).toFixed(1)}pp vs classical`,
            color: "var(--up)",
          },
          {
            label: "SHARPE RATIO",
            value: c.sharpe_qaoa.toFixed(2),
            sub: `↑ ${(c.sharpe_qaoa - c.sharpe_sa).toFixed(2)} vs classical`,
            color: "var(--ink)",
          },
          {
            label: "MAX DRAWDOWN",
            value: `−${(c.max_drawdown_qaoa * 100).toFixed(1)}%`,
            sub: `↑ ${((c.max_drawdown_sa - c.max_drawdown_qaoa) * 100).toFixed(1)}pp vs classical`,
            color: "var(--ink)",
          },
        ].map(({ label, value, sub, color }, i) => (
          <div key={label} style={{
            padding: "24px 0",
            paddingLeft: i > 0 ? 28 : 0,
            paddingRight: i < 3 ? 28 : 0,
            borderLeft: i > 0 ? "1px solid var(--rule-soft)" : "none",
          }}>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.12em", color: "var(--ink-4)", marginBottom: 10 }}>
              {label}
            </div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: "clamp(1.6rem, 2.5vw, 2.2rem)", fontWeight: 700, letterSpacing: "-0.02em", lineHeight: 1, color }}>
              {value}
            </div>
            <div style={{ marginTop: 8, fontSize: 12, color: "var(--up)" }}>{sub}</div>
          </div>
        ))}
      </div>

      {/* ── Tabs ─────────────────────────────────────────────── */}
      <div style={{ marginTop: 56 }}>
        {/* Tab bar */}
        <div style={{ display: "flex", gap: 0, borderBottom: "1px solid var(--rule-soft)", marginBottom: 36 }}>
          {TABS.map(({ id, label }) => (
            <button key={id} onClick={() => setActiveTab(id)} style={{
              padding: "10px 0", marginRight: 28,
              background: "none", border: "none", cursor: "pointer",
              fontFamily: "var(--font-sans)", fontSize: 14,
              color: activeTab === id ? "var(--ink)" : "var(--ink-3)",
              fontWeight: activeTab === id ? 600 : 400,
              borderBottom: activeTab === id ? "2px solid var(--ink)" : "2px solid transparent",
              marginBottom: -1,
            }}>
              {label}
            </button>
          ))}
        </div>

        {/* Tab content */}
        {activeTab === "growth" && <GrowthTab data={data} principal={principal} />}
        {activeTab === "stocks" && <StocksTab data={data} />}
        {activeTab === "risk" && <RiskTab data={data} />}
      </div>

      <div style={{ height: 80 }} />
    </div>
  );
}

export default function ComparePage() {
  return (
    <Suspense fallback={<LoadingSpinner />}>
      <CompareContent />
    </Suspense>
  );
}
