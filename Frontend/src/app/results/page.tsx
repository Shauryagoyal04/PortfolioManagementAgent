"use client";

import { useSearchParams, useRouter } from "next/navigation";
import { useEffect, useState, Suspense } from "react";
import { analyzePortfolio } from "@/lib/api";
import { PortfolioResponse, PortfolioRequest } from "@/lib/types";
import LoadingSpinner from "@/components/LoadingSpinner";
import PortfolioSummary from "@/components/PortfolioSummary";
import PortfolioValueChart from "@/components/PortfolioValueChart";
import AllocationChart from "@/components/AllocationChart";
import AllocationTable from "@/components/AllocationTable";
import RiskMetrics from "@/components/RiskMetrics";
import RegimeInfo from "@/components/RegimeInfo";
import WeightsChart from "@/components/WeightsChart";

function ResultsContent() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const [data, setData] = useState<PortfolioResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const principal = Number(searchParams.get("principal")) || 10000;
    const risk = (searchParams.get("risk") || "medium") as PortfolioRequest["risk_tolerance"];
    const timeframe = Number(searchParams.get("timeframe")) || 3;
    const returnParam = searchParams.get("return");

    const params: PortfolioRequest = {
      principal_amount: principal,
      risk_tolerance: risk,
      time_frame: timeframe,
    };
    if (returnParam) {
      params.expected_return = Number(returnParam);
    }

    analyzePortfolio(params)
      .then(setData)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [searchParams]);

  if (loading) return <LoadingSpinner />;

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center p-4">
        <div className="bg-white rounded-xl border border-red-200 p-8 max-w-md text-center">
          <p className="text-red-600 font-medium mb-2">Analysis Failed</p>
          <p className="text-sm text-gray-500 mb-4">{error}</p>
          <button
            onClick={() => router.push("/")}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg text-sm cursor-pointer"
          >
            Try Again
          </button>
        </div>
      </div>
    );
  }

  if (!data) return null;

  return (
    <div className="min-h-screen p-4 md:p-8">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold text-gray-900">
              Portfolio Analysis Results
            </h1>
            <p className="text-sm text-gray-500">
              {data.data_start} to {data.data_end} | {data.investor_type} Investor
            </p>
          </div>
          <button
            onClick={() => router.push("/")}
            className="px-4 py-2 border border-gray-300 rounded-lg text-sm hover:bg-gray-50 cursor-pointer"
          >
            New Analysis
          </button>
        </div>

        {/* Summary Cards */}
        <PortfolioSummary
          capitalGain={data.capital_gain}
          finalValue={data.final_portfolio_value}
          totalReturnPct={data.total_return_pct}
          principalAmount={data.principal_amount}
          investorType={data.investor_type}
          riskScore={data.risk_score}
          sharpeRatio={data.risk_metrics.sharpe_ratio}
        />

        {/* Portfolio Value Chart */}
        <PortfolioValueChart
          data={data.portfolio_values}
          principalAmount={data.principal_amount}
        />

        {/* Weights + Allocation Chart */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <WeightsChart weights={data.optimized_weights} />
          <AllocationChart
            data={data.monthly_allocations}
            assets={data.assets}
          />
        </div>

        {/* Risk + Regime */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <RiskMetrics metrics={data.risk_metrics} />
          <RegimeInfo
            currentRegime={data.current_regime_label}
            distribution={data.regime_distribution}
            dqnUsed={data.dqn_used}
            actionDistribution={data.action_distribution}
          />
        </div>

        {/* Monthly Allocation Table */}
        <AllocationTable
          data={data.monthly_allocations}
          assets={data.assets}
        />

        {/* Expected vs Actual */}
        <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
          <h3 className="text-lg font-semibold mb-3">Portfolio Details</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
            <div>
              <p className="text-gray-500">Expected Annual Return</p>
              <p className="font-semibold">
                {(data.expected_annual_return * 100).toFixed(2)}%
              </p>
            </div>
            <div>
              <p className="text-gray-500">Expected Annual Volatility</p>
              <p className="font-semibold">
                {(data.expected_annual_volatility * 100).toFixed(2)}%
              </p>
            </div>
            <div>
              <p className="text-gray-500">Actual Total Return</p>
              <p className="font-semibold">{data.total_return_pct.toFixed(2)}%</p>
            </div>
            <div>
              <p className="text-gray-500">Risk Score</p>
              <p className="font-semibold">{data.risk_score} / 16</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function ResultsPage() {
  return (
    <Suspense fallback={<LoadingSpinner />}>
      <ResultsContent />
    </Suspense>
  );
}
