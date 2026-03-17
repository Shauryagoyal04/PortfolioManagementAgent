"use client";

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import { DailyValue } from "@/lib/types";

interface Props {
  data: DailyValue[];
  principalAmount: number;
}

function formatDate(dateStr: string) {
  const d = new Date(dateStr);
  return d.toLocaleDateString("en-US", { month: "short", year: "2-digit" });
}

function formatDollar(value: number) {
  return `$${(value / 1000).toFixed(0)}k`;
}

export default function PortfolioValueChart({ data, principalAmount }: Props) {
  // Sample data for performance (show every 5th point)
  const sampled = data.filter((_, i) => i % 5 === 0 || i === data.length - 1);

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
      <h3 className="text-lg font-semibold mb-4">Portfolio Value Over Time</h3>
      <ResponsiveContainer width="100%" height={400}>
        <LineChart data={sampled}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis
            dataKey="date"
            tickFormatter={formatDate}
            tick={{ fontSize: 12 }}
            interval={Math.floor(sampled.length / 8)}
          />
          <YAxis tickFormatter={formatDollar} tick={{ fontSize: 12 }} />
          {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
          <Tooltip
            formatter={(value: any) => [
              `$${Number(value).toLocaleString()}`,
              "Portfolio Value",
            ]}
            labelFormatter={(label: any) =>
              new Date(String(label)).toLocaleDateString("en-US", {
                month: "long",
                day: "numeric",
                year: "numeric",
              })
            }
          />
          <ReferenceLine
            y={principalAmount}
            stroke="#9ca3af"
            strokeDasharray="5 5"
            label={{
              value: "Initial",
              position: "right",
              fill: "#9ca3af",
              fontSize: 12,
            }}
          />
          <Line
            type="monotone"
            dataKey="value"
            stroke="#2563eb"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 4 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
