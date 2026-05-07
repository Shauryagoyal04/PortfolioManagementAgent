"""
5-Stage Portfolio Pipeline
==========================

Stage 1 — LSTM: Predict expected returns per asset (one model per stock)
Stage 2 — HMM:  Detect market regime (bull/bear/sideways) + transition matrix
Stage 3 — DQN:  Strategy controller (risk level, max assets, rebalance trigger)
Stage 4 — QAOA: Quantum asset selection (binary inclusion vector)
Stage 5 — Markowitz: Weight allocation on selected assets

The stages connect as follows:
  LSTM → predicted returns R̂ + covariance Σ
  HMM  → regime label + transition matrix
  DQN  ← (R̂, regime, portfolio state) → strategy params (λ, k, rebalance)
  QAOA ← (R̂, Σ, k from DQN) → selected asset subset
  Markowitz ← (selected R̂, selected Σ, λ) → final weights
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
#  Stage 1 — LSTM: Per-asset return prediction
# ══════════════════════════════════════════════════════════════════

def _get_lstm_predictions(price_df, asset_names):
    """
    Run per-stock LSTM models to get predicted returns and signals.

    Returns:
        predicted_returns: array (n,) — average predicted return per asset
        signals: array (T,) — aggregate daily signal (+1/-1/0) across all assets
        per_asset_signals: dict of {ticker: signal_array}
        covariance_matrix: array (n, n) — covariance of prediction residuals
    """
    from models.lstm_model import load_lstm_model, has_trained_model
    from models.regime_model import MarketRegimeDetector, load_hmm_model
    from services.feature_engineering import add_features
    from sklearn.preprocessing import MinMaxScaler
    from app.config import LSTM_SEQ_LENGTH

    seq_len = LSTM_SEQ_LENGTH
    n_assets = len(asset_names)
    T = len(price_df)

    predicted_returns = np.zeros(n_assets)
    per_asset_signals = {}
    all_predictions = []  # for covariance estimation

    # Load saved HMM once — reused for regime feature across all assets (avoids 15 fresh HMM trainings)
    try:
        _saved_hmm = load_hmm_model()
    except Exception:
        _saved_hmm = None

    for idx, ticker in enumerate(asset_names):
        # Check if this stock has a trained model
        if not has_trained_model(ticker):
            per_asset_signals[ticker] = np.zeros(T)
            all_predictions.append(np.zeros(T))
            continue

        try:
            model = load_lstm_model(ticker=ticker)
            model.eval()
        except Exception:
            per_asset_signals[ticker] = np.zeros(T)
            all_predictions.append(np.zeros(T))
            continue

        # Build features for this stock
        if ticker in price_df.columns:
            series = price_df[ticker]
        else:
            per_asset_signals[ticker] = np.zeros(T)
            all_predictions.append(np.zeros(T))
            continue

        df = pd.DataFrame({"Close": series})
        df = add_features(df)

        # Use saved HMM for regime prediction — no retraining
        if _saved_hmm is not None:
            try:
                _det = MarketRegimeDetector()
                _det.model = _saved_hmm
                _feat = _det.prepare_features(df)
                df = df.loc[_feat.index].copy()
                df['regime'] = _det.predict_regime(_feat)
            except Exception:
                df = detect_market_regime(df)
        else:
            df = detect_market_regime(df)

        feature_columns = ['Return', 'MA_10', 'MA_50', 'Volatility', 'RSI', 'regime']

        if len(df) < seq_len + 1:
            per_asset_signals[ticker] = np.zeros(T)
            all_predictions.append(np.zeros(T))
            continue

        features = df[feature_columns].values
        scaler = MinMaxScaler()
        features_scaled = scaler.fit_transform(features)

        # Generate predictions — single batched forward pass instead of per-day loop
        signals = np.zeros(T)
        preds = np.zeros(T)

        n_steps = len(features_scaled) - seq_len
        if n_steps > 0:
            batch = np.stack([features_scaled[j:j + seq_len] for j in range(n_steps)])
            x_batch = torch.tensor(batch, dtype=torch.float32)
            with torch.no_grad():
                pred_batch = model(x_batch).squeeze(-1).numpy()

            price_index_set = set(price_df.index)
            for step, pred in enumerate(pred_batch):
                data_i = seq_len + step
                ts = df.index[data_i]
                pos = df.index.get_loc(ts) if ts in price_index_set else data_i
                preds[pos] = pred
                if pred > 0.002:
                    signals[pos] = 1.0
                elif pred < -0.002:
                    signals[pos] = -1.0

        # Average predicted return for this asset
        nonzero_preds = preds[preds != 0]
        predicted_returns[idx] = np.mean(nonzero_preds) if len(nonzero_preds) > 0 else 0.0

        per_asset_signals[ticker] = signals
        all_predictions.append(preds)

    # Aggregate signal: average across all assets
    all_signals = np.array([per_asset_signals[t] for t in asset_names])
    aggregate_signals = np.mean(all_signals, axis=0)

    # Covariance matrix from prediction series
    pred_matrix = np.array(all_predictions)  # (n_assets, T)
    # Use realized returns covariance as fallback, predictions for adjustment
    returns_matrix = price_df[asset_names].pct_change().dropna().values.T  # (n_assets, T-1)
    if returns_matrix.shape[1] > 30:
        covariance_matrix = np.cov(returns_matrix) * 252  # annualized
    else:
        covariance_matrix = np.eye(n_assets) * 0.04  # fallback

    return predicted_returns, aggregate_signals, per_asset_signals, covariance_matrix


# ══════════════════════════════════════════════════════════════════
#  Stage 2 — HMM: Regime detection
# ══════════════════════════════════════════════════════════════════

def _get_regime_info(price_df, asset_names, regime_proxy_series=None):
    """
    Detect market regime using HMM on Nifty 50 index (^NSEI) as the market proxy.
    Falls back to first portfolio asset if proxy data is unavailable.

    Returns:
        regimes: array of regime labels per day
        current_regime: int
        transition_matrix: (3, 3) array of transition probabilities
    """
    if regime_proxy_series is not None:
        # Align proxy to price_df index before building regime_df
        aligned = regime_proxy_series.reindex(price_df.index, method="ffill").bfill()
        regime_df = pd.DataFrame({"Close": aligned})
    else:
        regime_df = pd.DataFrame({"Close": price_df[asset_names[0]]})
    regime_df = detect_market_regime(regime_df)
    regimes = regime_df["regime"].values

    # Estimate transition matrix
    trans = np.zeros((3, 3))
    for i in range(len(regimes) - 1):
        trans[regimes[i], regimes[i + 1]] += 1
    row_sums = trans.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    transition_matrix = trans / row_sums

    # Align price_df index to regime_df
    aligned_index = regime_df.index
    price_df_aligned = price_df.loc[aligned_index]

    return regimes, int(regimes[-1]), transition_matrix, price_df_aligned


# ══════════════════════════════════════════════════════════════════
#  Stage 3 — DQN: Strategy controller
# ══════════════════════════════════════════════════════════════════

def _get_dqn_strategy(predicted_returns, regime_label, transition_matrix,
                       portfolio_state, num_assets, investor_type):
    """
    Use the DQN to select strategy parameters.
    Falls back to heuristic if no trained DQN model exists.

    Returns:
        strategy: dict with keys: risk_level, max_assets, rebalance
    """
    from models.dqn_agent import DQNAgent, build_dqn_state, decode_action, DQN_MODEL_PATH

    # Try loading trained DQN
    if os.path.exists(DQN_MODEL_PATH):
        try:
            from models.dqn_agent import get_state_size
            agent = DQNAgent.load(DQN_MODEL_PATH)
            agent.epsilon = 0.0  # pure exploitation at inference

            expected_state_size = get_state_size(num_assets)
            if agent.state_size != expected_state_size:
                print(f"DQN state size mismatch: model={agent.state_size}, "
                      f"current={expected_state_size} ({num_assets} assets). "
                      f"Retrain DQN with `python train_dqn.py`. Using heuristic fallback.")
                raise ValueError("state size mismatch")

            state = build_dqn_state(
                predicted_returns=predicted_returns,
                regime_label=regime_label,
                transition_matrix=transition_matrix,
                cash_ratio=portfolio_state.get("cash_ratio", 1.0),
                drawdown=portfolio_state.get("drawdown", 0.0),
                days_since_rebalance=portfolio_state.get("days_since_rebalance", 0),
                num_assets=num_assets,
            )

            action = agent.act_greedy(state)
            strategy = decode_action(action)
            print(f"DQN strategy: {strategy}")
            return strategy
        except Exception as e:
            print(f"DQN load failed ({e}), using heuristic fallback")

    # Heuristic fallback based on investor type + regime
    regime_map = {0: "bull", 1: "bear", 2: "sideways"}
    regime_name = regime_map.get(regime_label, "sideways")

    type_to_risk = {
        "Conservative": "Conservative",
        "Moderate": "Moderate",
        "Aggressive": "Aggressive",
    }

    # Adjust max assets by regime
    if regime_name == "bull":
        max_assets = 10 if investor_type == "Aggressive" else 8
    elif regime_name == "bear":
        max_assets = 5 if investor_type == "Conservative" else 8
    else:
        max_assets = 8

    return {
        "risk_level": type_to_risk.get(investor_type, "Moderate"),
        "max_assets": min(max_assets, num_assets),
        "rebalance": True,
    }


# ══════════════════════════════════════════════════════════════════
#  Stage 4 — QAOA: Quantum asset selection
# ══════════════════════════════════════════════════════════════════

def _qaoa_select(predicted_returns, covariance_matrix, strategy, asset_names):
    """
    Use QAOA to select which assets to include in the portfolio.

    Returns:
        selected_mask: binary array (n,)
        selected_names: list of selected ticker names
        selected_indices: list of indices into asset_names
    """
    from models.qaoa_optimizer import qaoa_select_assets

    risk_map = {"Conservative": 0.3, "Moderate": 0.5, "Aggressive": 0.7}
    risk_aversion = risk_map.get(strategy["risk_level"], 0.5)

    selection, selected_indices, energy = qaoa_select_assets(
        predicted_returns=predicted_returns,
        cov_matrix=covariance_matrix,
        target_k=strategy["max_assets"],
        risk_aversion=risk_aversion,
        num_qaoa_layers=1,
    )

    selected_names = [asset_names[i] for i in selected_indices]
    print(f"QAOA selected {len(selected_names)} assets: {selected_names}")

    return selection, selected_names, selected_indices


# ══════════════════════════════════════════════════════════════════
#  Stage 5 — Markowitz: Weight allocation on selected assets
# ══════════════════════════════════════════════════════════════════

def _markowitz_allocate(price_df, selected_names, expected_return=None, risk_free=0.07):
    """
    Run Markowitz optimization on only the selected assets.

    Returns:
        weights: array of weights for selected assets
        full_weights: array of weights for all assets (0 for non-selected)
        exp_ret, exp_vol: expected return and volatility
    """
    selected_returns = price_df[selected_names].pct_change().dropna()

    if expected_return is not None:
        weights, exp_ret, exp_vol = optimize_for_target_return(
            selected_returns, target_return=expected_return, risk_free_rate=risk_free
        )
    else:
        weights, exp_ret, exp_vol = optimize_portfolio(
            selected_returns, risk_free_rate=risk_free
        )

    return np.array(weights), exp_ret, exp_vol


# ══════════════════════════════════════════════════════════════════
#  Full Pipeline
# ══════════════════════════════════════════════════════════════════

def run_user_pipeline(
    principal_amount: float = 100000,
    risk_tolerance: str = "medium",
    time_frame: int = 3,
    expected_return: float = None,
    price_df=None,
    regime_proxy_series=None,
):
    """
    Full 5-stage pipeline for Indian stock portfolio.

    Stage 1: LSTM predicts returns for each asset (per-stock models)
    Stage 2: HMM detects market regime + transition matrix
    Stage 3: DQN selects strategy (risk level, max assets, rebalance)
    Stage 4: QAOA selects which assets to include (quantum optimization)
    Stage 5: Markowitz allocates weights on selected assets

    Monthly rebalancing blends all signals together.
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
            # Re-fetch if the cached CSV is missing most of DEFAULT_ASSETS
            # (happens when cache was built with the old 15-stock list)
            available_in_cache = [a for a in DEFAULT_ASSETS if a in price_df.columns]
            if len(available_in_cache) < len(DEFAULT_ASSETS) * 0.5:
                print(f"  Cached test data only has {len(price_df.columns)} stocks "
                      f"(need {len(DEFAULT_ASSETS)}). Re-fetching...")
                price_df = fetch_test_data(DEFAULT_ASSETS)
            else:
                # Filter to only stocks we have in DEFAULT_ASSETS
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
    #  STAGE 4 — QAOA: Asset selection
    # ══════════════════════════════════════════════════════════════
    print("\n[Stage 4] QAOA — Quantum asset selection...")
    selection_mask, selected_names, selected_indices = \
        _qaoa_select(predicted_returns, cov_matrix, strategy, asset_names)
    print(f"  Selected {len(selected_names)}/{num_assets} assets")

    # ══════════════════════════════════════════════════════════════
    #  STAGE 5 — Markowitz: Weight allocation
    # ══════════════════════════════════════════════════════════════
    print("\n[Stage 5] Markowitz — Allocating weights on selected assets...")
    selected_weights, exp_ret, exp_vol = \
        _markowitz_allocate(price_df, selected_names, expected_return)

    # Map selected weights back to full asset vector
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

    # Blend ratios by investor type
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
            # ── Re-run DQN each month to check rebalance trigger ──
            drawdown = (portfolio_val / peak_val) - 1.0
            portfolio_state = {
                "cash_ratio": 0.0,
                "drawdown": drawdown,
                "days_since_rebalance": days_since_rebalance,
            }

            # Use recent predicted returns for DQN state
            lookback = min(20, i + 1)
            recent_returns = returns.iloc[max(0, i - lookback):i + 1].mean().values if i > 0 else predicted_returns
            cur_regime = int(regimes[min(i, len(regimes) - 1)])

            month_strategy = _get_dqn_strategy(
                recent_returns, cur_regime, transition_matrix,
                portfolio_state, num_assets, investor_type
            )

            if month_strategy["rebalance"]:
                # Signal 1: Optimizer weights (with QAOA selection mask applied)
                opt_w = np.array(opt_weights, dtype=float)

                # Signal 2: Regime weights
                regime_w = get_regime_target_weights(cur_regime, num_assets, asset_names=asset_names)

                # Signal 3: LSTM-adjusted weights
                if i < len(lstm_signals):
                    recent_signal = np.mean(lstm_signals[max(0, i - lookback):i + 1])
                else:
                    recent_signal = 0.0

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
                blended = opt_r * opt_w + reg_r * regime_w + lstm_r * lstm_w
                current_weights = blended / blended.sum()

                days_since_rebalance = 0
            else:
                days_since_rebalance += 21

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

    # LSTM signal summary (aggregate across all assets)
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

        # Stage 3 & 4 info for frontend
        "dqn_strategy": strategy,
        "qaoa_selected_assets": selected_names,
        "qaoa_selection_mask": selection_mask.tolist(),

        "monthly_allocations": monthly_allocations,
        "portfolio_values": daily_values,

        "data_start": str(price_df.index[0].date()),
        "data_end": str(price_df.index[-1].date()),

        # Pipeline metadata
        "pipeline_stages": [
            "LSTM (per-asset return prediction)",
            "HMM (regime detection)",
            "DQN (strategy controller)",
            "QAOA (quantum asset selection)",
            "Markowitz (weight allocation)",
        ],
    }
