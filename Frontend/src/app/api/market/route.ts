import { NextResponse } from "next/server";

const SYMBOLS: { sym: string; yf: string }[] = [
  { sym: "NIFTY 50",  yf: "^NSEI" },
  { sym: "SENSEX",    yf: "^BSESN" },
  { sym: "BANKNIFTY", yf: "^NSEBANK" },
  { sym: "INDIA VIX", yf: "^INDIAVIX" },
  { sym: "USD/INR",   yf: "USDINR=X" },
  { sym: "GOLD",      yf: "GC=F" },
  { sym: "BRENT",     yf: "BZ=F" },
  { sym: "RELIANCE",  yf: "RELIANCE.NS" },
  { sym: "HDFCBANK",  yf: "HDFCBANK.NS" },
  { sym: "INFY",      yf: "INFY.NS" },
  { sym: "TCS",       yf: "TCS.NS" },
];

async function fetchQuote(yf: string): Promise<{ px: string; chg: string; up: boolean } | null> {
  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(yf)}?interval=1d&range=2d`;
    const res = await fetch(url, {
      headers: { "User-Agent": "Mozilla/5.0" },
      next: { revalidate: 60 },
    });
    if (!res.ok) return null;
    const json = await res.json();
    const meta = json?.chart?.result?.[0]?.meta;
    if (!meta) return null;

    const price: number = meta.regularMarketPrice ?? 0;
    const changePct: number = meta.regularMarketChangePercent ?? 0;

    const fmtPrice = price >= 10000
      ? price.toLocaleString("en-IN", { maximumFractionDigits: 0 })
      : price >= 100
      ? price.toLocaleString("en-IN", { maximumFractionDigits: 2 })
      : price.toFixed(4);

    const sign = changePct >= 0 ? "+" : "";
    return {
      px: fmtPrice,
      chg: `${sign}${changePct.toFixed(2)}%`,
      up: changePct >= 0,
    };
  } catch {
    return null;
  }
}

export async function GET() {
  const results = await Promise.allSettled(SYMBOLS.map((s) => fetchQuote(s.yf)));

  const tickers = SYMBOLS.map((s, i) => {
    const result = results[i];
    if (result.status === "fulfilled" && result.value) {
      return { sym: s.sym, ...result.value };
    }
    // fallback: empty so client uses its own static fallback
    return null;
  }).filter(Boolean);

  return NextResponse.json(tickers, {
    headers: { "Cache-Control": "public, s-maxage=60, stale-while-revalidate=30" },
  });
}
