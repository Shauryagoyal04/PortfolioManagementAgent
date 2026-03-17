"use client";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";

interface Props {
  weights: Record<string, number>;
}

const ASSET_COLORS: Record<string, string> = {
  AAPL: "#0088FE",
  MSFT: "#00C49F",
  GOOGL: "#FFBB28",
  SPY: "#FF8042",
  TLT: "#8884d8",
  GLD: "#FFD700",
};

export default function WeightsChart({ weights }: Props) {
  const data = Object.entries(weights).map(([asset, weight]) => ({
    asset,
    weight: +(weight * 100).toFixed(1),
  }));

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
      <h3 className="text-lg font-semibold mb-4">Optimized Weights</h3>
      <ResponsiveContainer width="100%" height={250}>
        <BarChart data={data}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis dataKey="asset" tick={{ fontSize: 12 }} />
          <YAxis
            tickFormatter={(v: number) => `${v}%`}
            tick={{ fontSize: 12 }}
          />
          {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
          <Tooltip formatter={(v: any) => [`${v}%`, "Weight"]} />
          <Bar dataKey="weight" radius={[4, 4, 0, 0]}>
            {data.map((entry) => (
              <Cell
                key={entry.asset}
                fill={ASSET_COLORS[entry.asset] || "#666"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
