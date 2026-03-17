"use client";

interface Props {
  capitalGain: number;
  finalValue: number;
  totalReturnPct: number;
  principalAmount: number;
  investorType: string;
  riskScore: number;
  sharpeRatio: number;
}

function formatMoney(n: number) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 0,
    maximumFractionDigits: 0,
  }).format(n);
}

export default function PortfolioSummary({
  capitalGain,
  finalValue,
  totalReturnPct,
  principalAmount,
  investorType,
  riskScore,
  sharpeRatio,
}: Props) {
  const isProfit = capitalGain >= 0;

  const cards = [
    {
      label: "Initial Investment",
      value: formatMoney(principalAmount),
      sub: `${investorType} (Score: ${riskScore})`,
      color: "text-gray-900",
    },
    {
      label: "Final Portfolio Value",
      value: formatMoney(finalValue),
      sub: `Sharpe: ${sharpeRatio.toFixed(2)}`,
      color: "text-blue-700",
    },
    {
      label: "Capital Gain",
      value: `${isProfit ? "+" : ""}${formatMoney(capitalGain)}`,
      sub: `${isProfit ? "+" : ""}${totalReturnPct.toFixed(2)}%`,
      color: isProfit ? "text-green-700" : "text-red-600",
    },
    {
      label: "Total Return",
      value: `${isProfit ? "+" : ""}${totalReturnPct.toFixed(2)}%`,
      sub: `Over investment period`,
      color: isProfit ? "text-green-700" : "text-red-600",
    },
  ];

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      {cards.map((card) => (
        <div
          key={card.label}
          className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm"
        >
          <p className="text-sm text-gray-500 mb-1">{card.label}</p>
          <p className={`text-2xl font-bold ${card.color}`}>{card.value}</p>
          <p className="text-xs text-gray-400 mt-1">{card.sub}</p>
        </div>
      ))}
    </div>
  );
}
