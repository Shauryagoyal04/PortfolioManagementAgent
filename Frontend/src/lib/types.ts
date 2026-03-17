export interface PortfolioRequest {
  principal_amount: number;
  risk_tolerance: "low" | "medium" | "high";
  time_frame: number;
  expected_return?: number;
}

export interface MonthlyAllocation {
  date: string;
  portfolio_value: number;
  [key: string]: number | string;
}

export interface DailyValue {
  date: string;
  value: number;
}

export interface RiskMetrics {
  sharpe_ratio: number;
  max_drawdown: number;
  var_95: number;
  volatility: number;
  risk_ok: boolean;
  breaches: string[];
}

export interface PortfolioResponse {
  principal_amount: number;
  risk_tolerance: string;
  time_frame: number;
  expected_return: number | null;

  risk_score: number;
  investor_type: string;

  assets: string[];
  optimized_weights: Record<string, number>;
  expected_annual_return: number;
  expected_annual_volatility: number;

  capital_gain: number;
  final_portfolio_value: number;
  total_return_pct: number;

  risk_metrics: RiskMetrics;

  current_regime: number;
  current_regime_label: string;
  regime_distribution: Record<string, number>;

  lstm_used: boolean;
  lstm_signal: {
    bullish_days: number;
    bearish_days: number;
    neutral_days: number;
  };

  monthly_allocations: MonthlyAllocation[];
  portfolio_values: DailyValue[];

  data_start: string;
  data_end: string;
}
