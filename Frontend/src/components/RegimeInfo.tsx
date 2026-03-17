"use client";

interface Props {
  currentRegime: string;
  distribution: Record<string, number>;
  dqnUsed?: boolean;
  actionDistribution?: Record<string, number> | null;
}

const REGIME_STYLES: Record<string, string> = {
  Bull: "bg-green-100 text-green-800 border-green-300",
  Bear: "bg-red-100 text-red-800 border-red-300",
  Sideways: "bg-yellow-100 text-yellow-800 border-yellow-300",
};

export default function RegimeInfo({ currentRegime, distribution, dqnUsed, actionDistribution }: Props) {
  const total = Object.values(distribution).reduce((a, b) => a + b, 0);

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
      <h3 className="text-lg font-semibold mb-4">Market Regime</h3>

      <div className="mb-4">
        <p className="text-xs text-gray-500 mb-1">Current Regime</p>
        <span
          className={`inline-block px-3 py-1 rounded-full text-sm font-medium border ${
            REGIME_STYLES[currentRegime] || "bg-gray-100 text-gray-700"
          }`}
        >
          {currentRegime}
        </span>
      </div>

      <div>
        <p className="text-xs text-gray-500 mb-2">Regime Distribution</p>
        <div className="space-y-2">
          {Object.entries(distribution).map(([regime, count]) => {
            const pct = ((count / total) * 100).toFixed(1);
            const barColor =
              regime === "Bull"
                ? "bg-green-500"
                : regime === "Bear"
                ? "bg-red-500"
                : "bg-yellow-500";
            return (
              <div key={regime}>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-gray-600">{regime}</span>
                  <span className="text-gray-500">
                    {count} days ({pct}%)
                  </span>
                </div>
                <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
                  <div
                    className={`h-full ${barColor} rounded-full`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* DQN Agent Info */}
      <div className="mt-5 pt-4 border-t border-gray-100">
        <h4 className="text-sm font-semibold text-gray-700 mb-2">DQN Agent</h4>
        {dqnUsed ? (
          <>
            <span className="inline-block px-2 py-0.5 rounded-full text-xs font-medium bg-blue-100 text-blue-800 border border-blue-300 mb-2">
              Active
            </span>
            {actionDistribution && (
              <div className="space-y-1 mt-2">
                {Object.entries(actionDistribution).map(([action, count]) => {
                  const actionTotal = Object.values(actionDistribution).reduce((a, b) => a + b, 0);
                  const pct = ((count / actionTotal) * 100).toFixed(1);
                  return (
                    <div key={action} className="flex justify-between text-xs">
                      <span className="text-gray-600">{action}</span>
                      <span className="text-gray-500">{count} days ({pct}%)</span>
                    </div>
                  );
                })}
              </div>
            )}
          </>
        ) : (
          <span className="inline-block px-2 py-0.5 rounded-full text-xs font-medium bg-gray-100 text-gray-600 border border-gray-300">
            Not Available
          </span>
        )}
      </div>
    </div>
  );
}
