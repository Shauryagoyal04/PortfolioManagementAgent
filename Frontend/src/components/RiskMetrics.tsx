"use client";

import { RiskMetrics as RiskMetricsType } from "@/lib/types";

interface Props {
  metrics: RiskMetricsType;
}

export default function RiskMetrics({ metrics }: Props) {
  const items = [
    {
      label: "Sharpe Ratio",
      value: metrics.sharpe_ratio.toFixed(2),
      good: metrics.sharpe_ratio > 0.5,
    },
    {
      label: "Max Drawdown",
      value: `${(metrics.max_drawdown * 100).toFixed(1)}%`,
      good: metrics.max_drawdown > -0.15,
    },
    {
      label: "Value at Risk (95%)",
      value: `${(metrics.var_95 * 100).toFixed(2)}%`,
      good: metrics.var_95 > -0.03,
    },
    {
      label: "Annualized Volatility",
      value: `${(metrics.volatility * 100).toFixed(1)}%`,
      good: metrics.volatility < 0.3,
    },
  ];

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-lg font-semibold">Risk Metrics</h3>
        <span
          className={`text-xs font-medium px-2 py-1 rounded-full ${
            metrics.risk_ok
              ? "bg-green-100 text-green-700"
              : "bg-red-100 text-red-700"
          }`}
        >
          {metrics.risk_ok ? "Within Limits" : "Risk Breach"}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-3">
        {items.map((item) => (
          <div key={item.label} className="p-3 bg-gray-50 rounded-lg">
            <p className="text-xs text-gray-500">{item.label}</p>
            <div className="flex items-center gap-2 mt-1">
              <span
                className={`w-2 h-2 rounded-full ${
                  item.good ? "bg-green-500" : "bg-red-500"
                }`}
              />
              <span className="text-lg font-semibold">{item.value}</span>
            </div>
          </div>
        ))}
      </div>
      {metrics.breaches.length > 0 && (
        <div className="mt-3 p-3 bg-red-50 rounded-lg">
          <p className="text-xs text-red-600 font-medium">Breaches:</p>
          <ul className="text-xs text-red-500 mt-1">
            {metrics.breaches.map((b, i) => (
              <li key={i}>{b}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
