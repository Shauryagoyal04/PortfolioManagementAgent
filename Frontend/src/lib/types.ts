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

  // QAOA pipeline fields
  qaoa_selected_assets?: string[];
  qaoa_selection_mask?: number[];

  // Classical SA pipeline fields
  sa_selected_assets?: string[];
  sa_selection_mask?: number[];

  pipeline_type?: string;
  pipeline_stages?: string[];

  monthly_allocations: MonthlyAllocation[];
  portfolio_values: DailyValue[];

  data_start: string;
  data_end: string;
}

export interface ComparisonSummary {
  selected_assets_qaoa: string[];
  selected_assets_sa: string[];
  sharpe_qaoa: number;
  sharpe_sa: number;
  total_return_pct_qaoa: number;
  total_return_pct_sa: number;
  final_value_qaoa: number;
  final_value_sa: number;
  max_drawdown_qaoa: number;
  max_drawdown_sa: number;
}

export interface CompareResponse {
  qaoa_pipeline: PortfolioResponse;
  classical_sa_pipeline: PortfolioResponse;
  comparison: ComparisonSummary;
}
