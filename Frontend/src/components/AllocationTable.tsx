"use client";

import { MonthlyAllocation } from "@/lib/types";

interface Props {
  data: MonthlyAllocation[];
  assets: string[];
}

export default function AllocationTable({ data, assets }: Props) {
  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm overflow-x-auto">
      <h3 className="text-lg font-semibold mb-4">
        Monthly Allocation Breakdown
      </h3>
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-gray-200">
            <th className="text-left py-2 px-3 font-medium text-gray-600">
              Date
            </th>
            <th className="text-right py-2 px-3 font-medium text-gray-600">
              Portfolio Value
            </th>
            {assets.map((asset) => (
              <th
                key={asset}
                className="text-right py-2 px-3 font-medium text-gray-600"
              >
                {asset}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.map((row, idx) => (
            <tr
              key={row.date}
              className={idx % 2 === 0 ? "bg-gray-50" : "bg-white"}
            >
              <td className="py-2 px-3 text-gray-700">
                {new Date(row.date).toLocaleDateString("en-US", {
                  month: "short",
                  year: "numeric",
                })}
              </td>
              <td className="py-2 px-3 text-right font-mono text-gray-800">
                ${row.portfolio_value.toLocaleString()}
              </td>
              {assets.map((asset) => {
                const weight = row[`${asset}_weight`] as number;
                const value = row[`${asset}_value`] as number;
                return (
                  <td
                    key={asset}
                    className="py-2 px-3 text-right font-mono text-gray-700"
                  >
                    <span className="text-gray-500">{weight.toFixed(1)}%</span>
                    <br />
                    <span className="text-xs text-gray-400">
                      ${value.toLocaleString()}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
