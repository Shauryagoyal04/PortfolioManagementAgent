"use client";

import { useEffect, useState } from "react";

interface TickerItem {
  sym: string;
  px: string;
  chg: string;
  up: boolean;
}

const FALLBACK: TickerItem[] = [
  { sym: "NIFTY 50",  px: "—",  chg: "—",     up: true  },
  { sym: "SENSEX",    px: "—",  chg: "—",     up: true  },
  { sym: "BANKNIFTY", px: "—",  chg: "—",     up: true  },
  { sym: "INDIA VIX", px: "—",  chg: "—",     up: false },
  { sym: "USD/INR",   px: "—",  chg: "—",     up: true  },
  { sym: "GOLD",      px: "—",  chg: "—",     up: true  },
  { sym: "BRENT",     px: "—",  chg: "—",     up: false },
  { sym: "RELIANCE",  px: "—",  chg: "—",     up: true  },
  { sym: "HDFCBANK",  px: "—",  chg: "—",     up: true  },
  { sym: "INFY",      px: "—",  chg: "—",     up: false },
  { sym: "TCS",       px: "—",  chg: "—",     up: true  },
];

export default function TickerTape() {
  const [tickers, setTickers] = useState<TickerItem[]>(FALLBACK);

  const fetchTickers = () => {
    fetch("/api/market")
      .then((r) => r.json())
      .then((data: TickerItem[]) => {
        if (Array.isArray(data) && data.length > 0) setTickers(data);
      })
      .catch(() => { /* keep last known data */ });
  };

  useEffect(() => {
    fetchTickers();
    const t = setInterval(fetchTickers, 60_000);
    return () => clearInterval(t);
  }, []);

  return (
    <div className="ticker-tape" aria-hidden="true">
      <div className="ticker-track">
        {[...tickers, ...tickers].map((t, i) => (
          <div className="ticker-item" key={i}>
            <span className="t-sym">{t.sym}</span>
            <span className="t-px">{t.px}</span>
            <span className={`t-chg ${t.up ? "up" : "dn"}`}>{t.chg}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
