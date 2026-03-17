"use client";

import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { MonthlyAllocation } from "@/lib/types";

interface Props {
  data: MonthlyAllocation[];
  assets: string[];
}

const ASSET_COLORS: Record<string, string> = {
  AAPL: "#0088FE",
  MSFT: "#00C49F",
  GOOGL: "#FFBB28",
  SPY: "#FF8042",
  TLT: "#8884d8",
  GLD: "#FFD700",
};

function formatDate(dateStr: string) {
  const d = new Date(dateStr);
  return d.toLocaleDateString("en-US", { month: "short", year: "2-digit" });
}

export default function AllocationChart({ data, assets }: Props) {
  // Transform data to show weight percentages
  const chartData = data.map((row) => {
    const entry: Record<string, string | number> = { date: row.date };
    for (const asset of assets) {
      entry[asset] = row[`${asset}_weight`] as number;
    }
    return entry;
  });

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
      <h3 className="text-lg font-semibold mb-4">
        Asset Allocation Over Time (%)
      </h3>
      <ResponsiveContainer width="100%" height={400}>
        <AreaChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis
            dataKey="date"
            tickFormatter={formatDate}
            tick={{ fontSize: 12 }}
          />
          <YAxis
            tick={{ fontSize: 12 }}
            tickFormatter={(v: number) => `${v}%`}
          />
          {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
          <Tooltip
            formatter={(value: any) => `${Number(value).toFixed(1)}%`}
            labelFormatter={(label: any) =>
              new Date(String(label)).toLocaleDateString("en-US", {
                month: "long",
                year: "numeric",
              })
            }
          />
          <Legend />
          {assets.map((asset) => (
            <Area
              key={asset}
              type="monotone"
              dataKey={asset}
              stackId="1"
              fill={ASSET_COLORS[asset] || "#999"}
              stroke={ASSET_COLORS[asset] || "#999"}
              fillOpacity={0.7}
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
