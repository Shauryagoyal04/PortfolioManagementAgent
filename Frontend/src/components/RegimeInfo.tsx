"use client";

interface Props {
  currentRegime: string;
  distribution: Record<string, number>;
  lstmUsed?: boolean;
  lstmSignal?: {
    bullish_days: number;
    bearish_days: number;
    neutral_days: number;
  };
}

const REGIME_STYLES: Record<string, string> = {
  Bull: "bg-green-100 text-green-800 border-green-300",
  Bear: "bg-red-100 text-red-800 border-red-300",
  Sideways: "bg-yellow-100 text-yellow-800 border-yellow-300",
};

export default function RegimeInfo({
  currentRegime,
  distribution,
  lstmUsed,
  lstmSignal,
}: Props) {
  const total = Object.values(distribution).reduce((a, b) => a + b, 0);

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
      <h3 className="text-lg font-semibold mb-4">Model Signals</h3>

      {/* HMM Regime */}
      <div className="mb-4">
        <p className="text-xs font-medium text-gray-500 mb-1">
          HMM — Current Regime
        </p>
        <span
          className={`inline-block px-3 py-1 rounded-full text-sm font-medium border ${
            REGIME_STYLES[currentRegime] || "bg-gray-100 text-gray-700"
          }`}
        >
          {currentRegime}
        </span>
      </div>

      <div className="mb-4">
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

      {/* LSTM Signal */}
      <div className="pt-3 border-t border-gray-100">
        <p className="text-xs font-medium text-gray-500 mb-2">
          LSTM — Price Direction Prediction
        </p>
        {lstmUsed && lstmSignal ? (
          <div className="space-y-1.5">
            {[
              {
                label: "Bullish",
                count: lstmSignal.bullish_days,
                color: "bg-green-500",
              },
              {
                label: "Bearish",
                count: lstmSignal.bearish_days,
                color: "bg-red-500",
              },
              {
                label: "Neutral",
                count: lstmSignal.neutral_days,
                color: "bg-gray-400",
              },
            ].map((item) => {
              const lstmTotal =
                lstmSignal.bullish_days +
                lstmSignal.bearish_days +
                lstmSignal.neutral_days;
              const pct = lstmTotal
                ? ((item.count / lstmTotal) * 100).toFixed(1)
                : "0";
              return (
                <div key={item.label}>
                  <div className="flex justify-between text-xs mb-0.5">
                    <span className="text-gray-600">{item.label}</span>
                    <span className="text-gray-500">
                      {item.count} days ({pct}%)
                    </span>
                  </div>
                  <div className="h-1.5 bg-gray-100 rounded-full overflow-hidden">
                    <div
                      className={`h-full ${item.color} rounded-full`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <span className="text-xs text-gray-400">Model not available</span>
        )}
      </div>
    </div>
  );
}
