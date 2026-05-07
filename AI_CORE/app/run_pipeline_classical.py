"""
5-Stage Classical Portfolio Pipeline (No QAOA)
===============================================

Identical to run_pipeline.py in every stage EXCEPT Stage 4, which uses
Simulated Annealing to solve the same QUBO problem classically instead of
the Qiskit quantum circuit.  All other stages — LSTM, HMM, DQN, Markowitz,
and the monthly rebalancing backtest — are unchanged.

Stage 1 — LSTM: Predict expected returns per asset (one model per stock)
Stage 2 — HMM:  Detect market regime (bull/bear/sideways) + transition matrix
Stage 3 — DQN:  Strategy controller (risk level, max assets, rebalance)
Stage 4 — SA:   Classical QUBO asset selection via Simulated Annealing
Stage 5 — Markowitz: Weight allocation on selected assets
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


# ══════════════════════════════════════════════════════════════════
#  Stages 1-3 & 5: identical helpers from run_pipeline
# ══════════════════════════════════════════════════════════════════

from app.run_pipeline import (
    _get_lstm_predictions,
    _get_regime_info,
    _get_dqn_strategy,
    _markowitz_allocate,
)


# ══════════════════════════════════════════════════════════════════
#  Stage 4 — SA: Classical QUBO asset selection
# ══════════════════════════════════════════════════════════════════

def _sa_select(predicted_returns, covariance_matrix, strategy, asset_names):
    """
    Select assets by solving the same QUBO as QAOA but with Simulated Annealing.

    Returns:
        selected_mask: binary float array (n,)
        selected_names: list of selected ticker names
        selected_indices: list of indices into asset_names
    """
    from models.sa_optimizer import sa_select_assets

    risk_map = {"Conservative": 0.3, "Moderate": 0.5, "Aggressive": 0.7}
    risk_aversion = risk_map.get(strategy["risk_level"], 0.5)

    selection, selected_indices, energy = sa_select_assets(
        predicted_returns=predicted_returns,
        cov_matrix=covariance_matrix,
        target_k=strategy["max_assets"],
        risk_aversion=risk_aversion,
    )

    selected_names = [asset_names[i] for i in selected_indices]
    print(f"SA-QUBO selected {len(selected_names)} assets (energy={energy:.4f}): {selected_names}")

    return selection, selected_names, selected_indices


# ══════════════════════════════════════════════════════════════════
#  Full Classical Pipeline
# ══════════════════════════════════════════════════════════════════

def run_classical_pipeline(
    principal_amount: float = 100000,
    risk_tolerance: str = "medium",
    time_frame: int = 3,
    expected_return: float = None,
    price_df=None,
    regime_proxy_series=None,
):
    """
    Full 5-stage classical pipeline for Indian stock portfolio.

    Stage 4 uses Simulated Annealing (classical QUBO) instead of QAOA.
    All other stages are identical to run_user_pipeline().
    """
    from app.config import DEFAULT_ASSETS, TEST_START
    from services.data_services import load_test_data, fetch_test_data, fetch_regime_proxy_data
    from services.investor_profile import InvestorProfile
    from data.raw.asset_universe import ASSET_SECTOR

    # ── Step 0: Investor Profile ───────────────────────────────────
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

    # ── Load 2021+ stock prices ────────────────────────────────────
    if price_df is None:
        try:
            price_df = load_test_data()
            available_in_cache = [a for a in DEFAULT_ASSETS if a in price_df.columns]
            if len(available_in_cache) < len(DEFAULT_ASSETS) * 0.5:
                print(f"  Cached test data only has {len(price_df.columns)} stocks "
                      f"(need {len(DEFAULT_ASSETS)}). Re-fetching...")
                price_df = fetch_test_data(DEFAULT_ASSETS)
            else:
                price_df = price_df[[c for c in price_df.columns if c in DEFAULT_ASSETS]]
        except FileNotFoundError:
            price_df = fetch_test_data(DEFAULT_ASSETS)

    # ── Fetch Nifty 50 index for regime detection ──────────────────
    if regime_proxy_series is None:
        try:
            regime_proxy_series = fetch_regime_proxy_data(start=TEST_START)
        except Exception as e:
            print(f"Warning: Could not fetch regime proxy (^NSEI): {e}. Falling back to first asset.")
            regime_proxy_series = None

    # Filter to time frame
    start_date = price_df.index[0]
    end_date = start_date + pd.DateOffset(years=time_frame)
    if end_date < price_df.index[-1]:
        price_df = price_df[:end_date]

    asset_names = list(price_df.columns)
    num_assets = len(asset_names)
    sectors = [ASSET_SECTOR.get(a, "growth") for a in asset_names]

    # ══════════════════════════════════════════════════════════════
    #  STAGE 1 — LSTM: Predict returns for each asset
    # ══════════════════════════════════════════════════════════════
    print("\n[Stage 1] LSTM — Predicting returns for all assets...")
    predicted_returns, lstm_signals, per_asset_signals, cov_matrix = \
        _get_lstm_predictions(price_df, asset_names)

    lstm_used = bool(np.any(lstm_signals != 0))
    print(f"  Predicted returns: {dict(zip(asset_names, np.round(predicted_returns, 6)))}")

    # ══════════════════════════════════════════════════════════════
    #  STAGE 2 — HMM: Regime detection
    # ══════════════════════════════════════════════════════════════
    print("\n[Stage 2] HMM — Detecting market regime (proxy: ^NSEI)...")
    regimes, current_regime, transition_matrix, price_df = \
        _get_regime_info(price_df, asset_names, regime_proxy_series)
    print(f"  Current regime: {current_regime} | Transition matrix shape: {transition_matrix.shape}")

    # ══════════════════════════════════════════════════════════════
    #  STAGE 3 — DQN: Strategy selection
    # ══════════════════════════════════════════════════════════════
    print("\n[Stage 3] DQN — Selecting strategy...")
    portfolio_state = {"cash_ratio": 1.0, "drawdown": 0.0, "days_since_rebalance": 0}
    strategy = _get_dqn_strategy(
        predicted_returns, current_regime, transition_matrix,
        portfolio_state, num_assets, investor_type
    )
    print(f"  Strategy: {strategy}")

    # ══════════════════════════════════════════════════════════════
    #  STAGE 4 — SA-QUBO: Classical asset selection
    # ══════════════════════════════════════════════════════════════
    print("\n[Stage 4] SA-QUBO — Classical asset selection (Simulated Annealing)...")
    selection_mask, selected_names, selected_indices = \
        _sa_select(predicted_returns, cov_matrix, strategy, asset_names)
    print(f"  Selected {len(selected_names)}/{num_assets} assets")

    # ══════════════════════════════════════════════════════════════
    #  STAGE 5 — Markowitz: Weight allocation
    # ══════════════════════════════════════════════════════════════
    print("\n[Stage 5] Markowitz — Allocating weights on selected assets...")
    selected_weights, exp_ret, exp_vol = \
        _markowitz_allocate(price_df, selected_names, expected_return)

    full_weights = np.zeros(num_assets)
    for i, sel_idx in enumerate(selected_indices):
        full_weights[sel_idx] = selected_weights[i]
    opt_weights = full_weights

    print(f"  Weights: {dict(zip(asset_names, np.round(full_weights, 4)))}")

    # ══════════════════════════════════════════════════════════════
    #  Monthly Rebalancing Backtest (blends all 5 stages)
    # ══════════════════════════════════════════════════════════════
    print("\n[Backtest] Running monthly rebalancing simulation...")

    returns = price_df.pct_change().dropna()

    blend_ratios = {
        "Conservative": (0.25, 0.50, 0.25),
        "Moderate":     (0.35, 0.35, 0.30),
        "Aggressive":   (0.45, 0.25, 0.30),
    }
    opt_r, reg_r, lstm_r = blend_ratios.get(investor_type, (0.35, 0.35, 0.30))

    portfolio_val = principal_amount
    peak_val = principal_amount
    portfolio_values_list = []
    current_weights = np.array(opt_weights, dtype=float)
    prev_month = None
    monthly_allocations = []
    days_since_rebalance = 0

    for i, (date, day_return) in enumerate(returns.iterrows()):
        cur_month = (date.year, date.month)

        if cur_month != prev_month:
            drawdown = (portfolio_val / peak_val) - 1.0
            portfolio_state = {
                "cash_ratio": 0.0,
                "drawdown": drawdown,
                "days_since_rebalance": days_since_rebalance,
            }

            lookback = min(20, i + 1)
            recent_returns = returns.iloc[max(0, i - lookback):i + 1].mean().values if i > 0 else predicted_returns
            cur_regime = int(regimes[min(i, len(regimes) - 1)])

            month_strategy = _get_dqn_strategy(
                recent_returns, cur_regime, transition_matrix,
                portfolio_state, num_assets, investor_type
            )

            if month_strategy["rebalance"]:
                opt_w = np.array(opt_weights, dtype=float)
                regime_w = get_regime_target_weights(cur_regime, num_assets, asset_names=asset_names)

                if i < len(lstm_signals):
                    recent_signal = np.mean(lstm_signals[max(0, i - lookback):i + 1])
                else:
                    recent_signal = 0.0

                lstm_w = np.ones(num_assets) / num_assets
                if recent_signal > 0.1:
                    for j, s in enumerate(sectors):
                        if s == "growth":
                            lstm_w[j] = 0.12
                        elif s == "banking":
                            lstm_w[j] = 0.10
                        else:
                            lstm_w[j] = 0.04
                elif recent_signal < -0.1:
                    for j, s in enumerate(sectors):
                        if s == "defensive":
                            lstm_w[j] = 0.12
                        elif s == "banking":
                            lstm_w[j] = 0.06
                        else:
                            lstm_w[j] = 0.04
                lstm_w = lstm_w / lstm_w.sum()

                blended = opt_r * opt_w + reg_r * regime_w + lstm_r * lstm_w
                current_weights = blended / blended.sum()
                days_since_rebalance = 0
            else:
                days_since_rebalance += 21

            allocation = {
                "date": date.strftime("%Y-%m-%d"),
                "portfolio_value": round(float(portfolio_val), 2),
            }
            for j, asset in enumerate(price_df.columns):
                allocation[f"{asset}_weight"] = round(float(current_weights[j]) * 100, 2)
                allocation[f"{asset}_value"] = round(float(portfolio_val * current_weights[j]), 2)
            monthly_allocations.append(allocation)
            prev_month = cur_month

        day_portfolio_return = np.dot(day_return.values, current_weights)
        portfolio_val *= (1 + day_portfolio_return)
        peak_val = max(peak_val, portfolio_val)
        portfolio_values_list.append(portfolio_val)

    pv_series = pd.Series(portfolio_values_list, index=returns.index)
    final_value = pv_series.iloc[-1]

    daily_values = [
        {"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
        for d, v in pv_series.items()
    ]

    # ── Risk Metrics ───────────────────────────────────────────────
    risk_mgr = RiskManager()
    port_returns = pv_series.pct_change().dropna().values
    risk_metrics = risk_mgr.check_risk(pv_series.values, port_returns)

    # ── Regime Summary ─────────────────────────────────────────────
    regime_labels = {0: "Bull", 1: "Bear", 2: "Sideways"}
    unique, counts = np.unique(regimes, return_counts=True)
    regime_distribution = {
        regime_labels.get(int(r), f"State {r}"): int(c)
        for r, c in zip(unique, counts)
    }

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

        # Stage 3 & 4 info
        "dqn_strategy": strategy,
        "sa_selected_assets": selected_names,
        "sa_selection_mask": selection_mask.tolist(),

        "monthly_allocations": monthly_allocations,
        "portfolio_values": daily_values,

        "data_start": str(price_df.index[0].date()),
        "data_end": str(price_df.index[-1].date()),

        "pipeline_type": "classical_sa",
        "pipeline_stages": [
            "LSTM (per-asset return prediction)",
            "HMM (regime detection)",
            "DQN (strategy controller)",
            "SA-QUBO (classical asset selection via Simulated Annealing)",
            "Markowitz (weight allocation)",
        ],
    }
