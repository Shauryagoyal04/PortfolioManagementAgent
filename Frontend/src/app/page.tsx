"use client";

import { useState, useMemo } from "react";
import { useRouter } from "next/navigation";
import TickerTape from "@/components/TickerTape";
import TopBar from "@/components/TopBar";
import s from "./construct.module.css";

// ── Universe ──────────────────────────────────────────────
const UNIVERSE = [
  { sleeve: "Growth", stocks: [
    { ticker: "RELIANCE",   name: "Reliance Industries", beta: 1.08 },
    { ticker: "INFY",       name: "Infosys",             beta: 0.92 },
    { ticker: "WIPRO",      name: "Wipro",               beta: 0.88 },
    { ticker: "LT",         name: "Larsen & Toubro",     beta: 1.14 },
    { ticker: "BHARTIARTL", name: "Bharti Airtel",       beta: 0.71 },
  ]},
  { sleeve: "Banking", stocks: [
    { ticker: "HDFCBANK",  name: "HDFC Bank",           beta: 0.96 },
    { ticker: "ICICIBANK", name: "ICICI Bank",          beta: 1.02 },
    { ticker: "SBIN",      name: "State Bank of India", beta: 1.21 },
    { ticker: "KOTAKBANK", name: "Kotak Mahindra Bank", beta: 0.94 },
    { ticker: "AXISBANK",  name: "Axis Bank",           beta: 1.08 },
  ]},
  { sleeve: "Defensive", stocks: [
    { ticker: "ITC",       name: "ITC",                beta: 0.62 },
    { ticker: "HUL",       name: "Hindustan Unilever", beta: 0.55 },
    { ticker: "SUNPHARMA", name: "Sun Pharma",         beta: 0.68 },
    { ticker: "TITAN",     name: "Titan",              beta: 0.81 },
    { ticker: "MARUTI",    name: "Maruti Suzuki",      beta: 0.93 },
  ]},
];

type RiskId = "conservative" | "moderate" | "aggressive";

const RISK_PROFILES: { id: RiskId; label: string; sub: string; desc: string;
  metrics: { vol: string; maxDd: string; sharpe: string; sleeves: { def: number; bnk: number; gro: number } } }[] = [
  { id: "conservative", label: "Conservative", sub: "Capital preservation",
    desc: "Defensive sleeve overweight. Lower drawdown, modest upside. Suits near-term goals.",
    metrics: { vol: "8–11%", maxDd: "−9%", sharpe: "0.78", sleeves: { def: 60, bnk: 25, gro: 15 } } },
  { id: "moderate", label: "Moderate", sub: "Balanced",
    desc: "Diversified across factor sleeves with regime-aware tilts. Default for most mandates.",
    metrics: { vol: "12–16%", maxDd: "−14%", sharpe: "0.94", sleeves: { def: 35, bnk: 35, gro: 30 } } },
  { id: "aggressive", label: "Aggressive", sub: "Growth-oriented",
    desc: "Growth sleeve overweight, higher beta tolerance. Long horizon recommended.",
    metrics: { vol: "18–24%", maxDd: "−15%", sharpe: "1.06", sleeves: { def: 15, bnk: 30, gro: 55 } } },
];

const PIPELINE = [
  { code: "01", name: "LSTM",      desc: "Per-asset 20-day return & volatility forecast via sequence model.",         status: "READY" },
  { code: "02", name: "HMM",       desc: "Hidden Markov regime detection — bull / sideways / bear state.",            status: "READY" },
  { code: "03", name: "DQN",       desc: "Deep Q-network decides risk level, max assets, and rebalance trigger.",     status: "READY" },
  { code: "04", name: "QAOA",      desc: "Quantum approximate optimizer selects the final asset subset.",             status: "READY" },
  { code: "05", name: "MARKOWITZ", desc: "Mean-variance optimizer assigns weights given regime covariance.",          status: "READY" },
];

const RISK_TO_API: Record<RiskId, "low" | "medium" | "high"> = {
  conservative: "low", moderate: "medium", aggressive: "high",
};

// ── Helpers ──────────────────────────────────────────────
const fmtINR = (n: number) => {
  const str = String(n).replace(/[^\d]/g, "");
  if (!str) return "";
  const last3 = str.slice(-3);
  const rest  = str.slice(0, -3);
  return rest ? rest.replace(/\B(?=(\d{2})+(?!\d))/g, ",") + "," + last3 : last3;
};
const inrToWords = (n: number) => {
  if (!n) return "";
  if (n >= 1e7) return `₹${(n / 1e7).toFixed(2)} Cr`;
  if (n >= 1e5) return `₹${(n / 1e5).toFixed(2)} L`;
  if (n >= 1e3) return `₹${(n / 1e3).toFixed(1)} k`;
  return `₹${n}`;
};

// ── Sub-components ───────────────────────────────────────
function FrontierMini({ risk }: { risk: RiskId }) {
  const pts: [number, number][] = [];
  for (let i = 0; i <= 40; i++) {
    const x = i / 40;
    const y = Math.pow(x, 0.55);
    pts.push([+(20 + x * 220).toFixed(4), +(110 - y * 85).toFixed(4)]);
  }
  const path = "M " + pts.map((p) => p.join(" ")).join(" L ");
  const markerX = risk === "conservative" ? 0.18 : risk === "moderate" ? 0.5 : 0.82;
  const my = Math.pow(markerX, 0.55);
  const mx = +(20 + markerX * 220).toFixed(4);
  const mY = +(110 - my * 85).toFixed(4);
  return (
    <svg viewBox="0 0 260 130" className={s.frontierSvg}>
      {[0, 1, 2, 3].map((i) => (
        <line key={"h" + i} x1="20" x2="240" y1={25 + i * 28} y2={25 + i * 28} className={s.gridLine} />
      ))}
      {[0, 1, 2, 3, 4].map((i) => (
        <line key={"v" + i} y1="25" y2="113" x1={20 + i * 55} x2={20 + i * 55} className={s.gridLine} />
      ))}
      {Array.from({ length: 22 }).map((_, i) => {
        const seed = (i * 9301 + 49297) % 233280;
        const r = seed / 233280;
        const cx = +(30 + r * 200).toFixed(4);
        const cy = +(100 - Math.pow(r, 0.7) * 70 - ((seed % 17) - 8) * 1.5).toFixed(4);
        return <circle key={i} cx={cx} cy={cy} r="1.6" className={s.assetDot} />;
      })}
      <path d={path} className={s.frontierCurve} />
      <circle cx={mx} cy={mY} r="5.5" className={s.frontierMarkerHalo} />
      <circle cx={mx} cy={mY} r="3.2" className={s.frontierMarker} />
      <text x="20" y="125" className={s.axisLbl}>RISK σ →</text>
      <text x="240" y="22" textAnchor="end" className={s.axisLbl}>RETURN μ →</text>
    </svg>
  );
}

function SleeveBar({ d, b, g }: { d: number; b: number; g: number }) {
  return (
    <div className={s.sleeveBar}>
      <div className={`${s.sleeveSeg} ${s.segDef}`} style={{ width: d + "%" }}><span>{d}</span></div>
      <div className={`${s.sleeveSeg} ${s.segBnk}`} style={{ width: b + "%" }}><span>{b}</span></div>
      <div className={`${s.sleeveSeg} ${s.segGro}`} style={{ width: g + "%" }}><span>{g}</span></div>
    </div>
  );
}

function RegimeStrip() {
  const fixed = [1,1,1,2,2,1,1,0,0,0,1,1,1,1,2,2,2,1,1,1,1,0,0,1,1,1,1,1,2,2,2,2,1,1,1,1,1,0,0,0,1,1,1,2,2,2,2,2,1,1,1,1,1,2,2,1,1,1,1,1];
  return (
    <div className={s.regimeStrip}>
      {fixed.map((st, i) => <div key={i} className={`${s.regimeCell} ${s["s" + st as "s0" | "s1" | "s2"]}`} />)}
    </div>
  );
}

// ── Page ─────────────────────────────────────────────────
export default function Home() {
  const router = useRouter();
  const [amount,    setAmount]    = useState(500000);
  const [risk,      setRisk]      = useState<RiskId>("moderate");
  const [horizon,   setHorizon]   = useState(3);
  const [excluded,  setExcluded]  = useState<Set<string>>(new Set());

  const profile = useMemo(() => RISK_PROFILES.find((p) => p.id === risk)!, [risk]);
  const includedCount = 262 - excluded.size;

  const toggleStock = (t: string) => {
    const n = new Set(excluded);
    if (n.has(t)) n.delete(t); else n.add(t);
    setExcluded(n);
  };

  const submit = () => {
    const params = new URLSearchParams({
      principal: String(amount),
      risk:      RISK_TO_API[risk],
      timeframe: String(horizon),
    });
    router.push(`/results?${params.toString()}`);
  };

  return (
    <div className="page">
      <TickerTape />
      <TopBar />

      <section className={s.hero}>
        <div>
          <div className={s.kicker}>
            <span className={s.kickerDot} />
            <span>NEW MANDATE</span>
          </div>
          <h1 className={s.heroTitle}>
            Construct a portfolio<br />
            <span className={s.heroTitleSerif}>tuned to your mandate.</span>
          </h1>
          <p className={s.heroSub}>
            A regime-aware allocator combining LSTM return forecasts, HMM state detection, DQN
            strategy control, QAOA quantum selection, and Markowitz mean-variance weighting.
          </p>
          <div className={s.heroStats}>
            <div className={s.stat}><div className={s.statK}>UNIVERSE</div><div className={s.statV}>262 <span className={s.statU}>NSE LARGE/MID-CAP</span></div></div>
            <div className={s.stat}><div className={s.statK}>TRAIN WINDOW</div><div className={s.statV}>2005–2020</div></div>
            <div className={s.stat}><div className={s.statK}>OUT-OF-SAMPLE</div><div className={s.statV}>2021 → TODAY</div></div>
            <div className={s.stat}><div className={s.statK}>REBALANCE</div><div className={s.statV}>DQN-DRIVEN</div></div>
          </div>
        </div>

        <div>
          <div className={s.pipelineCard}>
            <div className={s.cardHead}>
              <span className={s.cardHeadL}>ENGINE PIPELINE</span>
              <span>v4.2 · BUILD 2026.05</span>
            </div>
            {PIPELINE.map((p) => (
              <div className={s.pipeRow} key={p.code}>
                <div className={s.pipeCode}>{p.code}</div>
                <div>
                  <div className={s.pipeName}>{p.name}</div>
                  <div className={s.pipeDesc}>{p.desc}</div>
                </div>
                <div className={s.pipeStatus}>{p.status}</div>
              </div>
            ))}
            <div className={s.cardFoot}>
              <span>CURRENT REGIME</span>
              <RegimeStrip />
              <span className={s.regimeNow}>NEUTRAL · 64%</span>
            </div>
          </div>
        </div>
      </section>

      <main className={s.grid}>
        <section className={s.panel}>
          <div className={s.panelHead}>
            <span className={s.panelNum}>A.</span>
            <h2 className={s.panelTitle}>Mandate parameters</h2>
            <span className={s.panelMeta}>REQUIRED · 3 INPUTS</span>
          </div>

          <div className={s.field}>
            <div className={s.fieldHead}>
              <label htmlFor="amt">Principal capital</label>
              <span className={s.fieldMeta}>INR · ₹</span>
            </div>
            <div className={s.amountWrap}>
              <span className={`${s.amountPrefix} mono`}>₹</span>
              <input
                id="amt" type="text"
                className={`${s.amountInput} mono`}
                value={fmtINR(amount)}
                onChange={(e) => setAmount(parseInt(e.target.value.replace(/[^\d]/g, "") || "0", 10))}
              />
              <span className={s.amountSuffix}>{inrToWords(amount)}</span>
            </div>
            <div className={s.amtPresets}>
              {[100000, 500000, 1000000, 2500000, 10000000].map((v) => (
                <button key={v} type="button"
                  className={`${s.preset} ${amount === v ? s.isActive : ""}`}
                  onClick={() => setAmount(v)}>
                  {inrToWords(v)}
                </button>
              ))}
            </div>
          </div>

          <div className={s.field}>
            <div className={s.fieldHead}>
              <label>Investment approach</label>
              <span className={s.fieldMeta}>RISK PROFILE</span>
            </div>
            <div className={s.riskGrid}>
              {RISK_PROFILES.map((p) => {
                const active = p.id === risk;
                return (
                  <button type="button" key={p.id}
                    className={`${s.riskCard} ${active ? s.isActive : ""}`}
                    onClick={() => setRisk(p.id)}>
                    <div className={s.riskHead}>
                      <span className={s.riskName}>{p.label}</span>
                      <span className={s.riskSub}>{p.sub}</span>
                    </div>
                    <p className={s.riskDesc}>{p.desc}</p>
                    <div className={s.riskMetrics}>
                      <div><span>VOL</span><b className="mono">{p.metrics.vol}</b></div>
                      <div><span>MAX DD</span><b className="mono">{p.metrics.maxDd}</b></div>
                      <div><span>SHARPE</span><b className="mono">{p.metrics.sharpe}</b></div>
                    </div>
                    <SleeveBar d={p.metrics.sleeves.def} b={p.metrics.sleeves.bnk} g={p.metrics.sleeves.gro} />
                    <div className={s.sleeveLegend}>
                      <span><i className={`${s.sw} ${s.def}`}/>DEF</span>
                      <span><i className={`${s.sw} ${s.bnk}`}/>BNK</span>
                      <span><i className={`${s.sw} ${s.gro}`}/>GRO</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className={s.field}>
            <div className={s.fieldHead}>
              <label>Investment horizon</label>
              <span className={s.fieldMeta}>{horizon === 1 ? "1 YEAR" : `${horizon} YEARS`}</span>
            </div>
            <div className={s.horizon}>
              <input type="range" min={1} max={5} step={1}
                value={horizon}
                onChange={(e) => setHorizon(parseInt(e.target.value, 10))}
                className={s.horizonRange}
              />
              <div className={s.horizonTicks}>
                {[1,2,3,4,5].map((y) => (
                  <button type="button" key={y}
                    className={`${s.tick} ${horizon === y ? s.isActive : ""}`}
                    onClick={() => setHorizon(y)}>{y}Y</button>
                ))}
              </div>
              <div className={s.horizonBands}>
                <span>SHORT</span>
                <span>MEDIUM</span>
                <span>LONG</span>
              </div>
            </div>
          </div>

        </section>

        <aside className={`${s.panel} ${s.previewPanel}`}>
          <div className={s.panelHead}>
            <span className={s.panelNum}>B.</span>
            <h2 className={s.panelTitle}>Mandate preview</h2>
            <span className={s.panelMeta}>LIVE</span>
          </div>

          <div className={s.prevSummary}>
            <div className={s.prevRow}>
              <div className={s.prevK}>CAPITAL</div>
              <div className={`${s.prevV} mono`}>₹ {fmtINR(amount)}</div>
              <div className={s.prevX}>{inrToWords(amount)}</div>
            </div>
            <div className={s.prevRow}>
              <div className={s.prevK}>APPROACH</div>
              <div className={s.prevV}>{profile.label}</div>
              <div className={s.prevX}>{profile.sub}</div>
            </div>
            <div className={s.prevRow}>
              <div className={s.prevK}>HORIZON</div>
              <div className={`${s.prevV} mono`}>{horizon}Y</div>
              <div className={s.prevX}>{horizon <= 2 ? "Short" : horizon <= 3 ? "Medium" : "Long"}-term</div>
            </div>
            <div className={s.prevRow}>
              <div className={s.prevK}>UNIVERSE</div>
              <div className={`${s.prevV} mono`}>{includedCount} / 262</div>
              <div className={s.prevX}>NSE large/mid-cap</div>
            </div>
          </div>

          <div className={s.prevSection}>
            <div className={s.prevSectionHead}>
              <span>EFFICIENT FRONTIER</span>
              <span className="mono dim">YOUR POINT</span>
            </div>
            <FrontierMini risk={risk} />
            <div className={`${s.frontierMeta} mono`}>
              <span>σ {profile.metrics.vol}</span>
              <span>μ_target {risk === "conservative" ? "9–11" : risk === "moderate" ? "13–16" : "18–22"}%</span>
              <span>SHARPE {profile.metrics.sharpe}</span>
            </div>
          </div>

          <div className={s.prevSection}>
            <div className={s.prevSectionHead}>
              <span>PROJECTED ALLOCATION</span>
              <span className="mono dim">PRE-OPTIMIZATION</span>
            </div>
            <SleeveBar d={profile.metrics.sleeves.def} b={profile.metrics.sleeves.bnk} g={profile.metrics.sleeves.gro} />
            <div className={s.projList}>
              <div><span><i className={`${s.sw} ${s.def}`}/>Defensive</span><b className="mono">{profile.metrics.sleeves.def}%</b></div>
              <div><span><i className={`${s.sw} ${s.bnk}`}/>Banking</span><b className="mono">{profile.metrics.sleeves.bnk}%</b></div>
              <div><span><i className={`${s.sw} ${s.gro}`}/>Growth</span><b className="mono">{profile.metrics.sleeves.gro}%</b></div>
            </div>
          </div>

          <button type="button" className={s.cta} onClick={submit}>
            <span>Run optimization</span>
            <span className={s.ctaR}>↵ ENTER</span>
          </button>
          <div className={s.ctaNote}>
            Estimated runtime ~ <b className="mono">2–4 min</b>. Output: weights, frontier, regime path, drawdown profile, backtest 2021→.
          </div>
        </aside>
      </main>

      <footer className="foot">
        <div className="mono">
          MODEL TRAINED 2005–2020 · OUT-OF-SAMPLE 2021→ · NOT INVESTMENT ADVICE · FOR RESEARCH USE
        </div>
        <div className="mono">
          DATA NSE / BSE · LATENCY 142ms · BUILD 2026.05.07
        </div>
      </footer>
    </div>
  );
}
