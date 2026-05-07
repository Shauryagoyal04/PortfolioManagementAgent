"use client";

import { useSearchParams } from "next/navigation";
import { useEffect, useState, Suspense } from "react";
import { comparePortfolios } from "@/lib/api";
import { PortfolioRequest, CompareResponse, MonthlyAllocation } from "@/lib/types";
import LoadingSpinner from "@/components/LoadingSpinner";
import TopBar from "@/components/TopBar";
import TickerTape from "@/components/TickerTape";
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend,
} from "recharts";

function formatINR(value: number): string {
  return "₹" + new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 }).format(Math.round(value));
}

function fmtMonth(dateStr: string): string {
  const d = new Date(dateStr);
  return d.toLocaleDateString("en-IN", { month: "short", year: "2-digit" });
}

function fmtYAxis(value: number): string {
  if (value >= 100000) return `₹${(value / 100000).toFixed(1)}L`;
  if (value >= 1000) return `₹${(value / 1000).toFixed(0)}k`;
  return `₹${value}`;
}

// Extract ticker keys from a MonthlyAllocation row (keys ending in _weight)
function getTickerWeights(row: MonthlyAllocation): Record<string, number> {
  const result: Record<string, number> = {};
  for (const key of Object.keys(row)) {
    if (key.endsWith("_weight") && typeof row[key] === "number") {
      result[key.replace("_weight", "")] = row[key] as number;
    }
  }
  return result;
}

// Build stacked area chart data: each entry has date + weight per ticker
function buildDriftData(allocations: MonthlyAllocation[], tickers: string[]) {
  return allocations.map((row) => {
    const entry: Record<string, string | number> = { date: row.date };
    for (const ticker of tickers) {
      entry[ticker] = (row[`${ticker}_weight`] as number) ?? 0;
    }
    return entry;
  });
}

const PALETTE = [
  "#1a1a1a", "#6b6b6b", "#9ca3af", "#d1d5db",
  "#374151", "#4b5563", "#9ca3af", "#6b7280",
  "#111827", "#1f2937", "#374151", "#4b5563",
];

function AnalysisContent() {
  const searchParams = useSearchParams();
  const [allocations, setAllocations] = useState<MonthlyAllocation[]>([]);
  const [principal, setPrincipal] = useState(0);
  const [risk, setRisk] = useState("");
  const [timeframe, setTimeframe] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const p = Number(searchParams.get("principal")) || 10000;
    const r = (searchParams.get("risk") || "medium") as PortfolioRequest["risk_tolerance"];
    const tf = Number(searchParams.get("timeframe")) || 3;
    const returnParam = searchParams.get("return");

    const params: PortfolioRequest = { principal_amount: p, risk_tolerance: r, time_frame: tf };
    if (returnParam) params.expected_return = Number(returnParam);

    setPrincipal(p);
    setRisk(r);
    setTimeframe(tf);

    const cacheKey = JSON.stringify(params);

    try {
      const cached = sessionStorage.getItem("compareData");
      const cachedKey = sessionStorage.getItem("compareDataKey");
      if (cached && cachedKey === cacheKey) {
        const res: CompareResponse = JSON.parse(cached);
        setAllocations(res.qaoa_pipeline.monthly_allocations ?? []);
        setLoading(false);
        return;
      }
    } catch { /* fall through */ }

    comparePortfolios(params)
      .then((res: CompareResponse) => {
        try {
          sessionStorage.setItem("compareData", JSON.stringify(res));
          sessionStorage.setItem("compareDataKey", cacheKey);
        } catch { /* storage full */ }
        setAllocations(res.qaoa_pipeline.monthly_allocations ?? []);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [searchParams]);

  if (loading) return <LoadingSpinner />;

  if (error) {
    return (
      <div style={{ minHeight: "60vh", display: "flex", alignItems: "center", justifyContent: "center" }}>
        <div style={{ textAlign: "center", maxWidth: 400 }}>
          <p style={{ color: "var(--dn)", fontWeight: 600, marginBottom: 8 }}>Failed to load</p>
          <p style={{ color: "var(--ink-3)", fontSize: 13 }}>{error}</p>
        </div>
      </div>
    );
  }

  if (!allocations.length) {
    return (
      <div className="page">
        <TickerTape />
        <TopBar />
        <p style={{ marginTop: 64, color: "var(--ink-3)" }}>No rebalancing data available. Run an optimization first.</p>
      </div>
    );
  }

  // Derive tickers from first row
  const firstRow = allocations[0];
  const tickers = Object.keys(getTickerWeights(firstRow)).sort((a, b) => {
    const wA = (firstRow[`${a}_weight`] as number) ?? 0;
    const wB = (firstRow[`${b}_weight`] as number) ?? 0;
    return wB - wA;
  });

  const driftData = buildDriftData(allocations, tickers);
  const riskLabel = risk === "low" ? "Conservative" : risk === "high" ? "Aggressive" : "Moderate";

  return (
    <div className="page">
      <TickerTape />
      <TopBar />

      {/* Header */}
      <div style={{ marginTop: 48 }}>
        <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.18em", color: "var(--ink-4)", marginBottom: 12 }}>
          REBALANCING HISTORY
        </div>
        <h1 style={{ fontSize: "clamp(2rem, 4vw, 3rem)", fontWeight: 700, letterSpacing: "-0.02em", margin: 0 }}>
          {allocations.length} monthly snapshots
        </h1>
        <p style={{ marginTop: 12, fontSize: 14, color: "var(--ink-3)" }}>
          {formatINR(principal)} · {riskLabel} · {timeframe}yr horizon · {tickers.length} holdings
        </p>
      </div>

      {/* Weight drift area chart */}
      <section style={{ marginTop: 56 }}>
        <h2 style={{ fontFamily: "var(--font-sans)", fontSize: 18, fontWeight: 600, marginBottom: 4 }}>
          Weight drift over time
        </h2>
        <p style={{ color: "var(--ink-3)", fontSize: 13, marginBottom: 24 }}>
          How the portfolio allocation shifted across each rebalancing period.
        </p>
        <ResponsiveContainer width="100%" height={300}>
          <AreaChart data={driftData} margin={{ top: 4, right: 16, bottom: 0, left: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--rule-softer)" vertical={false} />
            <XAxis
              dataKey="date"
              tickFormatter={fmtMonth}
              tick={{ fontSize: 11, fontFamily: "var(--font-mono)", fill: "var(--ink-4)" }}
              axisLine={false}
              tickLine={false}
              interval={Math.floor(driftData.length / 6)}
            />
            <YAxis
              tickFormatter={(v) => `${v}%`}
              tick={{ fontSize: 11, fontFamily: "var(--font-mono)", fill: "var(--ink-4)" }}
              axisLine={false}
              tickLine={false}
              width={40}
            />
            <Tooltip
              contentStyle={{ background: "var(--ink)", border: "none", borderRadius: 4, padding: "10px 14px" }}
              labelStyle={{ color: "var(--ink-4)", fontSize: 11, fontFamily: "var(--font-mono)" }}
              itemStyle={{ color: "var(--paper)", fontSize: 11, fontFamily: "var(--font-mono)" }}
              formatter={(v: number, name: string) => [`${v.toFixed(1)}%`, name]}
              labelFormatter={(label) => new Date(String(label)).toLocaleDateString("en-IN", { month: "long", year: "numeric" })}
            />
            <Legend
              iconType="square"
              iconSize={8}
              wrapperStyle={{ fontSize: 11, fontFamily: "var(--font-mono)", paddingTop: 16 }}
            />
            {tickers.slice(0, 12).map((ticker, i) => (
              <Area
                key={ticker}
                type="monotone"
                dataKey={ticker}
                stackId="1"
                stroke={PALETTE[i % PALETTE.length]}
                fill={PALETTE[i % PALETTE.length]}
                fillOpacity={0.7}
                dot={false}
                strokeWidth={1}
              />
            ))}
          </AreaChart>
        </ResponsiveContainer>
      </section>

      {/* Month-by-month table */}
      <section style={{ marginTop: 64, paddingBottom: 80 }}>
        <h2 style={{ fontFamily: "var(--font-sans)", fontSize: 18, fontWeight: 600, marginBottom: 24 }}>
          Month-by-month breakdown
        </h2>

        {allocations.map((row, idx) => {
          const weights = getTickerWeights(row);
          const sortedTickers = Object.entries(weights)
            .filter(([, weight]) => weight > 0)
            .sort(([, a], [, b]) => b - a);
          const maxWeight = sortedTickers[0]?.[1] ?? 1;
          const prevRow = idx > 0 ? allocations[idx - 1] : null;
          const valueDiff = prevRow ? row.portfolio_value - prevRow.portfolio_value : null;

          return (
            <div key={row.date} style={{
              marginBottom: 32,
              borderTop: "1px solid var(--rule-soft)",
              paddingTop: 24,
            }}>
              {/* Month header */}
              <div style={{ display: "flex", alignItems: "baseline", gap: 24, marginBottom: 16 }}>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: 13, fontWeight: 600, letterSpacing: "0.06em" }}>
                  {new Date(row.date).toLocaleDateString("en-IN", { month: "long", year: "numeric" })}
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: 18, fontWeight: 700 }}>
                  {formatINR(row.portfolio_value)}
                </div>
                {valueDiff !== null && (
                  <div style={{
                    fontFamily: "var(--font-mono)", fontSize: 12,
                    color: valueDiff >= 0 ? "var(--up)" : "var(--dn)",
                  }}>
                    {valueDiff >= 0 ? "+" : ""}{formatINR(valueDiff)}
                  </div>
                )}
              </div>

              {/* Holdings grid */}
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {sortedTickers.map(([ticker, weight]) => {
                  const value = row[`${ticker}_value`] as number | undefined;
                  return (
                    <div key={ticker} style={{ display: "grid", gridTemplateColumns: "90px 1fr 70px 90px", gap: 12, alignItems: "center" }}>
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, fontWeight: 500 }}>{ticker}</div>
                      <div style={{ height: 4, background: "var(--rule-softer)", borderRadius: 2, overflow: "hidden" }}>
                        <div style={{ height: "100%", width: `${(weight / maxWeight) * 100}%`, background: "var(--ink)", borderRadius: 2 }} />
                      </div>
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, textAlign: "right", color: "var(--ink-3)" }}>
                        {weight.toFixed(1)}%
                      </div>
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, textAlign: "right" }}>
                        {value !== undefined ? formatINR(value) : "—"}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </section>
    </div>
  );
}

export default function AnalysisPage() {
  return (
    <Suspense fallback={<LoadingSpinner />}>
      <AnalysisContent />
    </Suspense>
  );
}
