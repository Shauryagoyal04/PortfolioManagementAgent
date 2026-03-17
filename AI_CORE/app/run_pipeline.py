"""
Full pipeline: Data → Features → LSTM → Regime Detection → Portfolio Optimization →
RL Agent → Execution → Risk Monitoring
"""

import sys
import os
import numpy as np
import torch

# Ensure AI_CORE is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.raw.asset_universe import ASSETS
from services.data_services import fetch_multi_asset_data, load_multi_asset_data
from services.feature_engineering import add_features
from services.regime_detection import detect_market_regime, detect_regime_from_model
from services.risk_manager import RiskManager
from services.rebalancer import should_rebalance, get_regime_target_weights
from services.portfolio_backtest import backtest_portfolio
from services.visualization import plot_portfolio, plot_market_regimes

from models.portfolio_optimizer import optimize_portfolio
from models.regime_model import load_hmm_model, save_hmm_model, MarketRegimeDetector
from models.lstm_model import load_lstm_model
from models.dqn_agent import DQNAgent

from env.portfolio_env import PortfolioEnvironment


def run_pipeline(fetch_new_data=False, use_rl=True):
    """
    Run the full portfolio management pipeline.

    Args:
        fetch_new_data: If True, download fresh data from Yahoo Finance.
        use_rl: If True, use the RL agent for execution; otherwise use optimizer weights.
    """

    # ── Step 1: Data ──────────────────────────────────────────────────
    print("\n[1/7] Loading market data...")

    if fetch_new_data:
        price_df = fetch_multi_asset_data(ASSETS)
    else:
        try:
            price_df = load_multi_asset_data()
        except FileNotFoundError:
            print("No cached data found. Fetching from Yahoo Finance...")
            price_df = fetch_multi_asset_data(ASSETS)

    print(f"  Data shape: {price_df.shape}")
    print(f"  Assets: {list(price_df.columns)}")

    # ── Step 2: Regime Detection ──────────────────────────────────────
    print("\n[2/7] Detecting market regimes...")

    returns = price_df.pct_change().dropna()

    import pandas as pd
    regime_df = pd.DataFrame({"Close": price_df.iloc[:, 0]})
    regime_df = detect_market_regime(regime_df)

    regimes = regime_df["regime"].values

    print(f"  Regime distribution: {dict(zip(*np.unique(regimes, return_counts=True)))}")

    # Align price_df with regime data
    price_df = price_df.loc[regime_df.index]

    # ── Step 3: Portfolio Optimization (Markowitz) ────────────────────
    print("\n[3/7] Optimizing portfolio (Markowitz)...")

    aligned_returns = price_df.pct_change().dropna()
    opt_weights, expected_ret, expected_vol = optimize_portfolio(aligned_returns)

    print("  Optimized weights:")
    for asset, w in zip(price_df.columns, opt_weights):
        print(f"    {asset}: {w:.4f}")
    print(f"  Expected annual return: {expected_ret:.4f}")
    print(f"  Expected annual volatility: {expected_vol:.4f}")

    # ── Step 4: RL Agent Execution ────────────────────────────────────
    if use_rl:
        print("\n[4/7] Running RL agent...")

        env = PortfolioEnvironment(
            price_df,
            predicted_returns=None,
            regimes=regimes[:len(price_df)],
        )

        state = env.reset()
        state_size = len(state)
        action_size = 4

        # Try to load a trained agent, otherwise use a fresh one
        try:
            agent = DQNAgent.load()
            agent.epsilon = 0.05  # low exploration for execution
            print("  Loaded trained RL agent.")
        except Exception:
            agent = DQNAgent(state_size, action_size)
            agent.epsilon = 0.1
            print("  No trained agent found, using fresh agent.")

        done = False
        portfolio_values = []
        actions_taken = []

        while not done:
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)

            portfolio_values.append(info["portfolio_value"])
            actions_taken.append(action)

            state = next_state

        portfolio_values = np.array(portfolio_values)
        final_weights = env.weights

    else:
        print("\n[4/7] Using optimizer weights (RL skipped)...")

        portfolio_values_series, _ = backtest_portfolio(price_df, opt_weights)
        portfolio_values = portfolio_values_series.values
        final_weights = opt_weights

    # ── Step 5: Risk Assessment ───────────────────────────────────────
    print("\n[5/7] Assessing portfolio risk...")

    risk_mgr = RiskManager()
    port_returns = np.diff(portfolio_values) / (portfolio_values[:-1] + 1e-9)
    risk_metrics = risk_mgr.check_risk(portfolio_values, port_returns)

    print(f"  Sharpe Ratio:     {risk_metrics['sharpe_ratio']:.4f}")
    print(f"  Max Drawdown:     {risk_metrics['max_drawdown']:.4f}")
    print(f"  Value at Risk:    {risk_metrics['var_95']:.4f}")
    print(f"  Volatility:       {risk_metrics['volatility']:.4f}")
    if risk_metrics["breaches"]:
        print(f"  Risk breaches: {risk_metrics['breaches']}")
    else:
        print("  All risk limits OK")

    # ── Step 6: Rebalancing Check ─────────────────────────────────────
    print("\n[6/7] Checking rebalancing triggers...")

    current_regime = regimes[-1] if len(regimes) > 0 else 0
    target_weights = get_regime_target_weights(current_regime, len(price_df.columns))

    needs_rebalance = should_rebalance(final_weights, target_weights, threshold=0.05)
    print(f"  Current regime: {current_regime}")
    print(f"  Rebalance needed: {needs_rebalance}")

    if needs_rebalance:
        print(f"  Suggested target weights:")
        for asset, w in zip(price_df.columns, target_weights):
            print(f"    {asset}: {w:.4f}")

    # ── Step 7: Results Summary ───────────────────────────────────────
    print("\n[7/7] Pipeline complete!")

    results = {
        "assets": list(price_df.columns),
        "optimized_weights": opt_weights.tolist(),
        "final_weights": final_weights.tolist() if hasattr(final_weights, 'tolist') else list(final_weights),
        "expected_return": float(expected_ret),
        "expected_volatility": float(expected_vol),
        "risk_metrics": {
            "sharpe_ratio": risk_metrics["sharpe_ratio"],
            "max_drawdown": risk_metrics["max_drawdown"],
            "var_95": risk_metrics["var_95"],
            "volatility": risk_metrics["volatility"],
        },
        "current_regime": int(current_regime),
        "rebalance_needed": needs_rebalance,
        "final_portfolio_value": float(portfolio_values[-1]),
    }

    return results, portfolio_values


def run_user_pipeline(
    principal_amount: float = 10000,
    risk_tolerance: str = "medium",
    time_frame: int = 5,
    expected_return: float = None,
):
    """
    Run the full pipeline for a specific user's investment parameters.
    Models are pre-trained on 2010-2020 data.
    Results are generated on 2021+ data.
    """
    import pandas as pd
    from app.config import DEFAULT_ASSETS
    from services.data_services import load_test_data, fetch_test_data
    from services.investor_profile import InvestorProfile
    from services.portfolio_backtest import backtest_portfolio_detailed
    from models.portfolio_optimizer import min_variance_portfolio, optimize_for_target_return

    # ── Step 1: Investor profile ───────────────────────────────────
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

    # ── Step 2: Load test data (2021+) ─────────────────────────────
    try:
        price_df = load_test_data()
    except FileNotFoundError:
        price_df = fetch_test_data(DEFAULT_ASSETS)

    # Trim to user's time_frame
    start_date = price_df.index[0]
    end_date = start_date + pd.DateOffset(years=time_frame)
    if end_date < price_df.index[-1]:
        price_df = price_df[:end_date]

    # ── Step 3: Regime Detection ───────────────────────────────────
    import pandas as _pd
    regime_df = _pd.DataFrame({"Close": price_df.iloc[:, 0]})
    regime_df = detect_market_regime(regime_df)
    regimes = regime_df["regime"].values
    price_df = price_df.loc[regime_df.index]

    # ── Step 4: Portfolio Optimization ─────────────────────────────
    aligned_returns = price_df.pct_change().dropna()

    if investor_type == "Conservative":
        opt_weights = min_variance_portfolio(aligned_returns)
        exp_ret = float(np.dot(opt_weights, aligned_returns.mean() * 252))
        exp_vol = float(np.sqrt(np.dot(opt_weights.T, np.dot(aligned_returns.cov() * 252, opt_weights))))
    elif expected_return is not None:
        # User specified a target return — optimize to achieve it with min risk
        opt_weights, exp_ret, exp_vol = optimize_for_target_return(
            aligned_returns, target_return=expected_return
        )
    else:
        opt_weights, exp_ret, exp_vol = optimize_portfolio(aligned_returns)

    # ── Step 5: Run DQN Agent + Regime-based Dynamic Backtest ──────
    #
    # Strategy: Use the DQN agent to pick a base action each day, then
    # blend DQN weights with regime-aware weights and Markowitz optimizer
    # weights. This gives us 3 signals:
    #   1. DQN (learned policy from 2010-2020 training)
    #   2. Regime (HMM-detected Bull/Bear/Sideways)
    #   3. Optimizer (Markowitz math)
    #
    import pandas as _pd2
    from services.rebalancer import get_regime_target_weights
    from collections import Counter

    dqn_used = False
    action_labels = {0: "Hold", 1: "Equal Weight", 2: "Overweight Stocks", 3: "Overweight Defensive"}
    action_distribution = None

    # DQN weight map (same as PortfolioEnvironment.step)
    dqn_action_weights = {
        1: np.ones(len(price_df.columns)) / len(price_df.columns),       # equal
        2: np.array([0.3, 0.3, 0.2, 0.1, 0.05, 0.05]),                  # stocks
        3: np.array([0.1, 0.1, 0.1, 0.2, 0.25, 0.25]),                  # defensive
    }

    # Blending ratios by investor type
    # [optimizer, regime, dqn]
    blend_ratios = {
        "Conservative": (0.2, 0.5, 0.3),
        "Moderate":     (0.3, 0.3, 0.4),
        "Aggressive":   (0.4, 0.2, 0.4),
    }
    opt_r, reg_r, dqn_r = blend_ratios.get(investor_type, (0.3, 0.3, 0.4))

    try:
        env = PortfolioEnvironment(
            price_df,
            predicted_returns=None,
            regimes=regimes[:len(price_df)],
            initial_cash=principal_amount,
        )
        state = env.reset()
        agent = DQNAgent.load()
        agent.epsilon = 0.0

        # Collect DQN actions for entire period
        done = False
        dqn_actions = []
        while not done:
            action = agent.act(state)
            dqn_actions.append(action)
            next_state, reward, done, info = env.step(action)
            state = next_state

        action_counts = Counter(dqn_actions)
        action_distribution = {
            action_labels.get(a, f"Action {a}"): c
            for a, c in action_counts.items()
        }
        dqn_used = True
    except Exception:
        dqn_used = False
        dqn_actions = None

    # Now run the actual backtest with blended weights
    returns = price_df.pct_change().dropna()
    num_assets = len(price_df.columns)

    portfolio_val = principal_amount
    portfolio_values_list = []
    current_weights = np.array(opt_weights, dtype=float)
    prev_month = None
    monthly_allocations = []
    prev_dqn_weights = np.array(opt_weights, dtype=float)

    for i, (date, day_return) in enumerate(returns.iterrows()):
        cur_month = (date.year, date.month)

        # Rebalance at each new month
        if cur_month != prev_month:
            # 1. Regime signal
            if i < len(regimes):
                regime = int(regimes[i])
                regime_w = get_regime_target_weights(regime, num_assets)
            else:
                regime_w = np.ones(num_assets) / num_assets

            # 2. DQN signal
            if dqn_used and dqn_actions is not None and i < len(dqn_actions):
                dqn_action = dqn_actions[i]
                if dqn_action == 0:
                    dqn_w = prev_dqn_weights  # hold = keep previous
                else:
                    dqn_w = dqn_action_weights.get(dqn_action, prev_dqn_weights)
                prev_dqn_weights = dqn_w
            else:
                dqn_w = np.array(opt_weights, dtype=float)

            # 3. Blend all three signals
            if dqn_used:
                blended = opt_r * opt_weights + reg_r * regime_w + dqn_r * dqn_w
            else:
                blended = 0.5 * opt_weights + 0.5 * regime_w

            current_weights = blended / blended.sum()

            # Record monthly allocation
            allocation = {
                "date": date.strftime("%Y-%m-%d"),
                "portfolio_value": round(float(portfolio_val), 2),
            }
            for j, asset in enumerate(price_df.columns):
                allocation[f"{asset}_weight"] = round(float(current_weights[j]) * 100, 2)
                allocation[f"{asset}_value"] = round(float(portfolio_val * current_weights[j]), 2)
            monthly_allocations.append(allocation)
            prev_month = cur_month

        # Daily portfolio return
        day_portfolio_return = np.dot(day_return.values, current_weights)
        portfolio_val *= (1 + day_portfolio_return)
        portfolio_values_list.append(portfolio_val)

    pv_series = _pd2.Series(portfolio_values_list, index=returns.index)
    final_value = pv_series.iloc[-1]

    daily_values = [
        {"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
        for d, v in pv_series.items()
    ]

    bt_results = {
        "initial_investment": float(principal_amount),
        "final_portfolio_value": round(float(final_value), 2),
        "capital_gain": round(float(final_value - principal_amount), 2),
        "total_return_pct": round(float((final_value / principal_amount - 1) * 100), 2),
    }

    portfolio_value = pv_series

    # ── Step 6: Risk Assessment ────────────────────────────────────
    risk_mgr = RiskManager()
    port_returns = portfolio_value.pct_change().dropna().values
    risk_metrics = risk_mgr.check_risk(portfolio_value.values, port_returns)

    # ── Step 7: Regime info ────────────────────────────────────────
    regime_labels = {0: "Bull", 1: "Bear", 2: "Sideways"}
    current_regime = int(regimes[-1])

    unique, counts = np.unique(regimes, return_counts=True)
    regime_distribution = {
        regime_labels.get(int(r), f"State {r}"): int(c)
        for r, c in zip(unique, counts)
    }

    # ── Compile results ────────────────────────────────────────────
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

        "capital_gain": bt_results["capital_gain"],
        "final_portfolio_value": bt_results["final_portfolio_value"],
        "total_return_pct": bt_results["total_return_pct"],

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

        "monthly_allocations": monthly_allocations,
        "portfolio_values": daily_values,

        "dqn_used": dqn_used,
        "action_distribution": action_distribution,

        "data_start": str(price_df.index[0].date()),
        "data_end": str(price_df.index[-1].date()),
    }


if __name__ == "__main__":
    results, portfolio_values = run_pipeline(fetch_new_data=False, use_rl=True)

    print("\n" + "=" * 50)
    print("PIPELINE RESULTS")
    print("=" * 50)
    for k, v in results.items():
        print(f"  {k}: {v}")

    plot_portfolio(portfolio_values)