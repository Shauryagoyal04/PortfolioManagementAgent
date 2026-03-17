"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

const RISK_OPTIONS = [
  {
    value: "low",
    label: "Conservative",
    desc: "Low risk, stable returns, capital preservation",
  },
  {
    value: "medium",
    label: "Moderate",
    desc: "Balanced risk-return, diversified approach",
  },
  {
    value: "high",
    label: "Aggressive",
    desc: "Higher risk, growth-oriented, long-term",
  },
];

const ASSET_GROUPS = [
  {
    label: "Growth",
    stocks: ["Reliance", "Infosys", "Wipro", "L&T", "Bharti Airtel"],
  },
  {
    label: "Banking",
    stocks: ["HDFC Bank", "ICICI Bank", "SBI", "Kotak Bank", "Axis Bank"],
  },
  {
    label: "Defensive",
    stocks: ["ITC", "Hindustan Unilever", "Sun Pharma", "Titan", "Maruti"],
  },
];

export default function Home() {
  const router = useRouter();
  const [principal, setPrincipal] = useState(100000);
  const [risk, setRisk] = useState("medium");
  const [timeFrame, setTimeFrame] = useState(3);
  const [expectedReturn, setExpectedReturn] = useState<string>("");

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const params = new URLSearchParams({
      principal: principal.toString(),
      risk,
      timeframe: timeFrame.toString(),
    });
    if (expectedReturn) {
      params.set("return", expectedReturn);
    }
    router.push(`/results?${params.toString()}`);
  };

  return (
    <div className="min-h-screen flex items-center justify-center p-4">
      <div className="w-full max-w-2xl">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-3xl font-bold text-gray-900 mb-2">
            AI Portfolio Manager
          </h1>
          <p className="text-gray-500">
            Indian stock portfolio optimization using LSTM prediction, HMM regime
            detection, and Markowitz optimization. Trained on 2005-2020, results
            from 2021 onwards.
          </p>
        </div>

        {/* Form Card */}
        <form
          onSubmit={handleSubmit}
          className="bg-white rounded-2xl border border-gray-200 shadow-sm p-8 space-y-6"
        >
          {/* Principal Amount */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Principal Amount (INR)
            </label>
            <input
              type="number"
              min={10000}
              step={10000}
              value={principal}
              onChange={(e) => setPrincipal(Number(e.target.value))}
              className="w-full px-4 py-3 rounded-lg border border-gray-300 focus:ring-2 focus:ring-blue-500 focus:border-blue-500 text-lg"
              required
            />
          </div>

          {/* Risk Tolerance */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Risk Tolerance
            </label>
            <div className="grid grid-cols-3 gap-3">
              {RISK_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setRisk(opt.value)}
                  className={`p-4 rounded-lg border-2 text-left transition-all cursor-pointer ${
                    risk === opt.value
                      ? "border-blue-500 bg-blue-50"
                      : "border-gray-200 hover:border-gray-300"
                  }`}
                >
                  <p className="font-medium text-sm">{opt.label}</p>
                  <p className="text-xs text-gray-500 mt-1">{opt.desc}</p>
                </button>
              ))}
            </div>
          </div>

          {/* Time Frame */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Investment Time Frame: {timeFrame} year{timeFrame > 1 ? "s" : ""}
            </label>
            <input
              type="range"
              min={1}
              max={5}
              value={timeFrame}
              onChange={(e) => setTimeFrame(Number(e.target.value))}
              className="w-full accent-blue-600"
            />
            <div className="flex justify-between text-xs text-gray-400 mt-1">
              <span>1 year</span>
              <span>3 years</span>
              <span>5 years</span>
            </div>
          </div>

          {/* Expected Return (Optional) */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Expected Annual Return (%) — Optional
            </label>
            <input
              type="number"
              min={0}
              max={100}
              step={0.5}
              value={expectedReturn}
              onChange={(e) => setExpectedReturn(e.target.value)}
              placeholder="e.g. 15"
              className="w-full px-4 py-3 rounded-lg border border-gray-300 focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
            />
          </div>

          {/* Asset Universe */}
          <div className="bg-gray-50 rounded-lg p-4">
            <p className="text-xs font-medium text-gray-500 mb-3">
              15 Indian Stocks (NSE)
            </p>
            <div className="space-y-2">
              {ASSET_GROUPS.map((group) => (
                <div key={group.label}>
                  <p className="text-xs text-gray-400 mb-1">{group.label}</p>
                  <div className="flex flex-wrap gap-1.5">
                    {group.stocks.map((s) => (
                      <span
                        key={s}
                        className="px-2 py-0.5 bg-white rounded-full text-xs text-gray-700 border border-gray-200"
                      >
                        {s}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Submit */}
          <button
            type="submit"
            className="w-full py-3 px-6 bg-blue-600 hover:bg-blue-700 text-white font-medium rounded-lg transition-colors text-lg cursor-pointer"
          >
            Analyze Portfolio
          </button>
        </form>
      </div>
    </div>
  );
}
