import { CompareResponse } from "./types";

function generateDailyValues(principal: number, totalReturn: number, days: number) {
  const values = [];
  const start = new Date("2021-01-15");
  let value = principal;
  const dailyGrowth = Math.pow(1 + totalReturn / 100, 1 / days);

  for (let i = 0; i < days; i++) {
    const date = new Date(start);
    date.setDate(start.getDate() + i);
    // add some noise
    const noise = 1 + (Math.random() - 0.49) * 0.012;
    value = value * dailyGrowth * noise;
    values.push({ date: date.toISOString().split("T")[0], value: Math.round(value * 100) / 100 });
  }
  return values;
}

function generateMonthlyAllocations(principal: number, assets: string[], weights: Record<string, number>, months: number) {
  const rows: Array<{ date: string; portfolio_value: number; [key: string]: number | string }> = [];
  const start = new Date("2021-01-01");
  let pv = principal;
  for (let i = 0; i < months; i++) {
    const date = new Date(start);
    date.setMonth(start.getMonth() + i);
    pv = pv * (1 + (0.018 + Math.random() * 0.01));
    const row: { date: string; portfolio_value: number; [key: string]: number | string } = {
      date: date.toISOString().split("T")[0],
      portfolio_value: Math.round(pv * 100) / 100,
    };
    for (const asset of assets) {
      const w = weights[asset] ?? 0;
      row[`${asset}_weight`] = w;
      row[`${asset}_value`] = Math.round(pv * (w / 100) * 100) / 100;
    }
    rows.push(row);
  }
  return rows;
}

const QAOA_ASSETS = ["RELIANCE", "HDFCBANK", "INFY", "ITC", "HINDUNILVR", "TCS", "WIPRO", "BAJFINANCE"];
const QAOA_WEIGHTS: Record<string, number> = {
  RELIANCE: 27.3, HDFCBANK: 18.5, INFY: 14.2, ITC: 11.8,
  HINDUNILVR: 10.1, TCS: 8.4, WIPRO: 5.9, BAJFINANCE: 3.8,
};

const SA_ASSETS = ["HDFCBANK", "TCS", "INFY", "ICICIBANK", "SBIN", "AXISBANK"];
const SA_WEIGHTS: Record<string, number> = {
  HDFCBANK: 28.0, TCS: 22.5, INFY: 18.3, ICICIBANK: 14.2, SBIN: 10.0, AXISBANK: 7.0,
};

const DAYS = 3 * 365;
const MONTHS = 36;

export const MOCK_COMPARE_RESPONSE: CompareResponse = {
  qaoa_pipeline: {
    principal_amount: 100000,
    risk_tolerance: "medium",
    time_frame: 3,
    expected_return: 0.148,
    risk_score: 8,
    investor_type: "Moderate",
    assets: QAOA_ASSETS,
    optimized_weights: QAOA_WEIGHTS,
    expected_annual_return: 0.148,
    expected_annual_volatility: 0.146,
    capital_gain: 95377,
    final_portfolio_value: 195377,
    total_return_pct: 95.38,
    risk_metrics: {
      sharpe_ratio: 1.72,
      max_drawdown: 0.131,
      var_95: 0.038,
      volatility: 0.146,
      risk_ok: true,
      breaches: [],
    },
    current_regime: 0,
    current_regime_label: "Sideways / Low-Volatility",
    regime_distribution: { "Bull": 0.28, "Sideways": 0.54, "Bear": 0.18 },
    lstm_used: true,
    lstm_signal: { bullish_days: 312, bearish_days: 198, neutral_days: 585 },
    qaoa_selected_assets: QAOA_ASSETS,
    qaoa_selection_mask: [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    pipeline_type: "Quantum (QAOA)",
    pipeline_stages: ["HMM", "LSTM", "DQN", "QAOA", "Markowitz"],
    monthly_allocations: generateMonthlyAllocations(100000, QAOA_ASSETS, QAOA_WEIGHTS, MONTHS),
    portfolio_values: generateDailyValues(100000, 95.38, DAYS),
    data_start: "2021-01-15",
    data_end: "2024-01-15",
  },
  classical_sa_pipeline: {
    principal_amount: 100000,
    risk_tolerance: "medium",
    time_frame: 3,
    expected_return: 0.12,
    risk_score: 7,
    investor_type: "Moderate",
    assets: SA_ASSETS,
    optimized_weights: SA_WEIGHTS,
    expected_annual_return: 0.12,
    expected_annual_volatility: 0.162,
    capital_gain: 54009,
    final_portfolio_value: 154009,
    total_return_pct: 54.01,
    risk_metrics: {
      sharpe_ratio: 1.31,
      max_drawdown: 0.172,
      var_95: 0.044,
      volatility: 0.162,
      risk_ok: true,
      breaches: [],
    },
    current_regime: 0,
    current_regime_label: "Sideways / Low-Volatility",
    regime_distribution: { "Bull": 0.28, "Sideways": 0.54, "Bear": 0.18 },
    lstm_used: false,
    lstm_signal: { bullish_days: 0, bearish_days: 0, neutral_days: 0 },
    sa_selected_assets: SA_ASSETS,
    sa_selection_mask: [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    pipeline_type: "Classical (SA)",
    pipeline_stages: ["HMM", "SA", "Markowitz"],
    monthly_allocations: generateMonthlyAllocations(100000, SA_ASSETS, SA_WEIGHTS, MONTHS),
    portfolio_values: generateDailyValues(100000, 54.01, DAYS),
    data_start: "2021-01-15",
    data_end: "2024-01-15",
  },
  comparison: {
    selected_assets_qaoa: QAOA_ASSETS,
    selected_assets_sa: SA_ASSETS,
    sharpe_qaoa: 1.72,
    sharpe_sa: 1.31,
    total_return_pct_qaoa: 95.38,
    total_return_pct_sa: 54.01,
    final_value_qaoa: 195377,
    final_value_sa: 154009,
    max_drawdown_qaoa: 0.131,
    max_drawdown_sa: 0.172,
  },
};
