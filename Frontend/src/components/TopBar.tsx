"use client";

import { useEffect, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Suspense } from "react";
import Link from "next/link";

const RESULT_NAV_ITEMS = [
  { label: "Results",  href: "/results" },
  { label: "Analysis", href: "/analysis" },
  { label: "Compare",  href: "/compare" },
];

function NavItems() {
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const router = useRouter();
  const qs = searchParams.toString();

  // On the construct/landing page, show no tab navigation
  if (pathname === "/") return <nav className="topnav" />;

  return (
    <nav className="topnav">
      <button
        className="nav-item"
        onClick={() => router.push("/")}
        style={{ background: "none", border: "none", fontFamily: "inherit", color: "var(--ink-3)" }}
      >
        ← New Portfolio
      </button>
      <span style={{ color: "var(--rule-soft)", userSelect: "none" }}>|</span>
      {RESULT_NAV_ITEMS.map(({ label, href }) => {
        const isActive = pathname === href || pathname.startsWith(href);
        const dest = qs ? `${href}?${qs}` : href;
        return (
          <button
            key={href}
            className={`nav-item${isActive ? " is-active" : ""}`}
            onClick={() => router.push(dest)}
            style={{ background: "none", border: "none", fontFamily: "inherit" }}
          >
            {label}
          </button>
        );
      })}
    </nav>
  );
}

export default function TopBar() {
  const [now, setNow] = useState<Date | null>(null);

  useEffect(() => {
    setNow(new Date());
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  return (
    <header className="topbar">
      <Link href="/" style={{ textDecoration: "none", color: "inherit" }} className="brand">
        <div className="brand-mark">
          <svg viewBox="0 0 24 24" width="20" height="20">
            <path d="M3 20 L9 12 L13 16 L21 5" stroke="currentColor" strokeWidth="2" fill="none" strokeLinecap="square"/>
            <circle cx="9" cy="12"  r="1.6" fill="currentColor"/>
            <circle cx="13" cy="16" r="1.6" fill="currentColor"/>
            <circle cx="21" cy="5"  r="1.6" fill="currentColor"/>
          </svg>
        </div>
        <div className="brand-text">
          <div className="brand-name">QuantEdge<span className="brand-dot"> </span>AI</div>
          <div className="brand-sub">PORTFOLIO RESEARCH TERMINAL</div>
        </div>
      </Link>

      <Suspense fallback={<nav className="topnav" />}>
        <NavItems />
      </Suspense>

      <div className="top-meta">
        <div className="meta-row">
          <span className="meta-k">SESSION</span>
          <span className="meta-v live"><span className="dot-live"/>NSE LIVE</span>
        </div>
        <div className="meta-row">
          <span className="meta-k">IST</span>
          <span className="meta-v mono">
            {now ? now.toLocaleTimeString("en-IN", { hour12: false }) : "--:--:--"}
          </span>
        </div>
      </div>
    </header>
  );
}
