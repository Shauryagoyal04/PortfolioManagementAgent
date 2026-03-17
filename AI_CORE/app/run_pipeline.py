"""
Pipeline: Data → LSTM Prediction → HMM Regime → Markowitz Optimization → Backtest

3 Models used:
  1. LSTM   — predicts next-day return direction (bullish/bearish signal)
  2. HMM    — detects Bull/Bear/Sideways market regime
  3. Markowitz Optimizer — calculates ideal stock weights (math)

How they connect:
  Each month, we blend weights from 3 sources:
    - Optimizer weights (Markowitz math)
    - Regime weights (HMM-based sector allocation)
    - LSTM adjustment (shifts weights toward growth or defensive based on prediction)
"""

import sys
import os
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.regime_detection import detect_market_regime
from services.risk_manager import RiskManager
from services.rebalancer import get_regime_target_weights
from models.portfolio_optimizer import optimize_portfolio, optimize_for_target_return


def _get_lstm_signal(price_series):
    """
    Run LSTM on recent price data to predict next-day direction.
    Returns array of signals: +1 (bullish), -1 (bearish), 0 (neutral/failed)
    One signal per day.
    """
    from models.lstm_model import load_lstm_model
    from services.feature_engineering import add_features
    from sklearn.preprocessing import MinMaxScaler
    from app.config import LSTM_SEQ_LENGTH

    seq_len = LSTM_SEQ_LENGTH

    try:
        model = load_lstm_model()
        model.eval()
    except Exception:
        # No trained model — return neutral signals
        return np.zeros(len(price_series))

    # Build features same way as training
    df = pd.DataFrame({"Close": price_series})
    df = add_features(df)

    feature_columns = ['Return', 'MA_10', 'MA_50', 'Volatility', 'RSI', 'regime']

    # Need regime column — detect it
    df = detect_market_regime(df)

    if len(df) < seq_len + 1:
        return np.zeros(len(price_series))

    features = df[feature_columns].values
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    # Generate predictions for each day using rolling window
    signals = np.zeros(len(price_series))

    with torch.no_grad():
        for i in range(seq_len, len(features_scaled)):
            seq = features_scaled[i - seq_len:i]
            x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)
            pred = model(x).item()

            # Map to signal: positive prediction = bullish, negative = bearish
            if pred > 0.002:
                signals[df.index.get_loc(df.index[i])] = 1.0
            elif pred < -0.002:
                signals[df.index.get_loc(df.index[i])] = -1.0

    return signals


def run_user_pipeline(
    principal_amount: float = 100000,
    risk_tolerance: str = "medium",
    time_frame: int = 3,
    expected_return: float = None,
):
    """
    Full pipeline for Indian stock portfolio.
    Models trained on 2005-2020. Results shown on 2021+.
    """
    from app.config import DEFAULT_ASSETS
    from services.data_services import load_test_data, fetch_test_data
    from services.investor_profile import InvestorProfile
    from data.raw.asset_universe import ASSET_SECTOR

    # ── Step 1: Investor Profile ───────────────────────────────────
    profile_map = {
        "low":    {"income_level": "medium", "liquidity_need": "high"},
        "medium": {"income_level": "medium", "liquidity_need": "medium"},
        "high":   {"income_level": "high",   "liquidity_need": "low"},
    }
    defaults = profile_map.get(risk_tolerance, profile_map["medium"])

    profile = InvestorProfile(
        risk_tolerance=risk_tolerance,
        investment_horizon=time_frame,
        income_level=defaults["income_level"],
        liquidity_need=defaults["liquidity_need"],
    )
    risk_score = profile.calculate_risk_score()
    investor_type = profile.get_investor_type()

    # ── Step 2: Load 2021+ stock prices ────────────────────────────
    try:
        price_df = load_test_data()
    except FileNotFoundError:
        price_df = fetch_test_data(DEFAULT_ASSETS)

    start_date = price_df.index[0]
    end_date = start_date + pd.DateOffset(years=time_frame)
    if end_date < price_df.index[-1]:
        price_df = price_df[:end_date]

    # ── Step 3: HMM Regime Detection ──────────────────────────────
    regime_df = pd.DataFrame({"Close": price_df.iloc[:, 0]})
    regime_df = detect_market_regime(regime_df)
    regimes = regime_df["regime"].values
    price_df = price_df.loc[regime_df.index]

    # ── Step 4: LSTM Prediction Signal ────────────────────────────
    lstm_signals = _get_lstm_signal(price_df.iloc[:, 0])
    lstm_used = bool(np.any(lstm_signals != 0))

    # ── Step 5: Markowitz Optimization ─────────────────────────────
    aligned_returns = price_df.pct_change().dropna()
    risk_free = 0.07

    if expected_return is not None:
        opt_weights, exp_ret, exp_vol = optimize_for_target_return(
            aligned_returns, target_return=expected_return, risk_free_rate=risk_free
        )
    else:
        opt_weights, exp_ret, exp_vol = optimize_portfolio(
            aligned_returns, risk_free_rate=risk_free
        )

    # ── Step 6: Monthly Rebalancing Backtest ───────────────────────
    #
    # 3-signal blend each month:
    #   1. Optimizer weights (Markowitz)
    #   2. Regime weights (HMM sector-based)
    #   3. LSTM adjustment (shift toward growth or defensive)
    #
    # Blend ratios by investor type:
    #   Conservative: 25% optimizer + 50% regime + 25% LSTM-adjusted
    #   Moderate:     35% optimizer + 35% regime + 30% LSTM-adjusted
    #   Aggressive:   45% optimizer + 25% regime + 30% LSTM-adjusted

    returns = price_df.pct_change().dropna()
    num_assets = len(price_df.columns)
    asset_names = list(price_df.columns)
    sectors = [ASSET_SECTOR.get(a, "growth") for a in asset_names]

    blend_ratios = {
        "Conservative": (0.25, 0.50, 0.25),
        "Moderate":     (0.35, 0.35, 0.30),
        "Aggressive":   (0.45, 0.25, 0.30),
    }
    opt_r, reg_r, lstm_r = blend_ratios.get(investor_type, (0.35, 0.35, 0.30))

    portfolio_val = principal_amount
    portfolio_values_list = []
    current_weights = np.array(opt_weights, dtype=float)
    prev_month = None
    monthly_allocations = []

    for i, (date, day_return) in enumerate(returns.iterrows()):
        cur_month = (date.year, date.month)

        if cur_month != prev_month:
            # Signal 1: Regime weights
            if i < len(regimes):
                regime = int(regimes[i])
                regime_w = get_regime_target_weights(regime, num_assets, asset_names=asset_names)
            else:
                regime_w = np.ones(num_assets) / num_assets

            # Signal 2: LSTM-adjusted weights
            # Look at average LSTM signal over recent ~20 days
            lookback = min(20, i + 1)
            if i < len(lstm_signals):
                recent_signal = np.mean(lstm_signals[max(0, i - lookback):i + 1])
            else:
                recent_signal = 0.0

            # LSTM adjusts: bullish → boost growth+banking, bearish → boost defensive
            lstm_w = np.ones(num_assets) / num_assets
            if recent_signal > 0.1:  # bullish
                for j, s in enumerate(sectors):
                    if s == "growth":
                        lstm_w[j] = 0.12
                    elif s == "banking":
                        lstm_w[j] = 0.10
                    else:
                        lstm_w[j] = 0.04
            elif recent_signal < -0.1:  # bearish
                for j, s in enumerate(sectors):
                    if s == "defensive":
                        lstm_w[j] = 0.12
                    elif s == "banking":
                        lstm_w[j] = 0.06
                    else:
                        lstm_w[j] = 0.04
            lstm_w = lstm_w / lstm_w.sum()

            # Blend all 3 signals
            blended = opt_r * opt_weights + reg_r * regime_w + lstm_r * lstm_w
            current_weights = blended / blended.sum()

            # Record monthly snapshot
            allocation = {
                "date": date.strftime("%Y-%m-%d"),
                "portfolio_value": round(float(portfolio_val), 2),
            }
            for j, asset in enumerate(price_df.columns):
                allocation[f"{asset}_weight"] = round(float(current_weights[j]) * 100, 2)
                allocation[f"{asset}_value"] = round(float(portfolio_val * current_weights[j]), 2)
            monthly_allocations.append(allocation)
            prev_month = cur_month

        # Daily return
        day_portfolio_return = np.dot(day_return.values, current_weights)
        portfolio_val *= (1 + day_portfolio_return)
        portfolio_values_list.append(portfolio_val)

    pv_series = pd.Series(portfolio_values_list, index=returns.index)
    final_value = pv_series.iloc[-1]

    daily_values = [
        {"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
        for d, v in pv_series.items()
    ]

    # ── Step 7: Risk Metrics ───────────────────────────────────────
    risk_mgr = RiskManager()
    port_returns = pv_series.pct_change().dropna().values
    risk_metrics = risk_mgr.check_risk(pv_series.values, port_returns)

    # ── Step 8: Regime Summary ─────────────────────────────────────
    regime_labels = {0: "Bull", 1: "Bear", 2: "Sideways"}
    current_regime = int(regimes[-1])
    unique, counts = np.unique(regimes, return_counts=True)
    regime_distribution = {
        regime_labels.get(int(r), f"State {r}"): int(c)
        for r, c in zip(unique, counts)
    }

    # LSTM signal summary
    bullish_days = int(np.sum(lstm_signals > 0))
    bearish_days = int(np.sum(lstm_signals < 0))
    neutral_days = int(np.sum(lstm_signals == 0))

    # ── Return everything ──────────────────────────────────────────
    return {
        "principal_amount": principal_amount,
        "risk_tolerance": risk_tolerance,
        "time_frame": time_frame,
        "expected_return": expected_return,

        "risk_score": risk_score,
        "investor_type": investor_type,

        "assets": list(price_df.columns),
        "optimized_weights": {
            asset: round(float(w), 4)
            for asset, w in zip(price_df.columns, opt_weights)
        },
        "expected_annual_return": round(float(exp_ret), 4),
        "expected_annual_volatility": round(float(exp_vol), 4),

        "capital_gain": round(float(final_value - principal_amount), 2),
        "final_portfolio_value": round(float(final_value), 2),
        "total_return_pct": round(float((final_value / principal_amount - 1) * 100), 2),

        "risk_metrics": {
            "sharpe_ratio": round(risk_metrics["sharpe_ratio"], 4),
            "max_drawdown": round(risk_metrics["max_drawdown"], 4),
            "var_95": round(risk_metrics["var_95"], 6),
            "volatility": round(risk_metrics["volatility"], 4),
            "risk_ok": risk_metrics["risk_ok"],
            "breaches": risk_metrics["breaches"],
        },

        "current_regime": current_regime,
        "current_regime_label": regime_labels.get(current_regime, f"State {current_regime}"),
        "regime_distribution": regime_distribution,

        "lstm_used": lstm_used,
        "lstm_signal": {
            "bullish_days": bullish_days,
            "bearish_days": bearish_days,
            "neutral_days": neutral_days,
        },

        "monthly_allocations": monthly_allocations,
        "portfolio_values": daily_values,

        "data_start": str(price_df.index[0].date()),
        "data_end": str(price_df.index[-1].date()),
    }
