"""
5-Stage Portfolio Pipeline, run as a walk-forward backtest
===========================================================

Stage 1 — LSTM: Predict next-day returns per asset (one model per stock)
Stage 2 — HMM:  Market regime of the NIFTY 50 (bull/bear/sideways) + transition matrix
Stage 3 — DQN:  Strategy controller (risk level, max assets, rebalance trigger)
Stage 4 — QAOA: Quantum asset selection (binary inclusion vector); or simulated
                annealing on the same QUBO (see run_pipeline_classical.py)
Stage 5 — Markowitz: Weight allocation on selected assets

At the start of every month the whole chain runs again using only data up to
the previous close:
  LSTM → expected return per asset (mean of its last 20 daily predictions)
  HMM  → regime label of that day (causal forward filter) + transition matrix
  DQN  ← (expected returns, regime, portfolio state) → (risk level, k, rebalance)
  QAOA ← (expected returns, covariance of the last year, k) → k selected assets
  Markowitz ← (selected returns, LSTM expectations) → weights
The new weights then trade from that day on, and drift with prices until the
next rebalance. Nothing from after a decision day is used to make it.

The month-by-month loop lives in PortfolioSim, which train_dqn.py also uses,
so the DQN is trained on exactly the inputs and trades it sees here.
"""

import sys
import os
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.risk_manager import RiskManager
from services.rebalancer import get_regime_target_weights
from models.portfolio_optimizer import optimize_portfolio, optimize_for_target_return
from models.regime_model import REGIME_LABELS, SIDEWAYS
from app.config import RISK_FREE_RATE

LOOKBACK_DAYS = 252      # history used for covariance and Markowitz
MIN_HISTORY_DAYS = 60    # returns needed before the first decision
SIGNAL_LOOKBACK = 20     # days of LSTM predictions averaged into one expectation
SIGNAL_THRESHOLD = 0.002 # daily predicted return that counts as a buy/sell signal

BLEND_RATIOS = {
    "Conservative": (0.25, 0.50, 0.25),
    "Moderate":     (0.35, 0.35, 0.30),
    "Aggressive":   (0.45, 0.25, 0.30),
}
RISK_MAP = {"Conservative": 0.3, "Moderate": 0.5, "Aggressive": 0.7}


# ══════════════════════════════════════════════════════════════════
#  Stage 1 — LSTM: Per-asset return prediction
# ══════════════════════════════════════════════════════════════════

def _get_lstm_predictions(price_df, asset_names, regime_series, out_of_sample_only=False):
    """
    Run each stock's saved LSTM over the whole price history.

    Returns:
        predictions: DataFrame (dates × assets). The value on date t is the
            predicted return for the next trading day, made from the 20-day
            window that ends on t. NaN where a stock has no current model.
        used: list of tickers that have predictions

    out_of_sample_only: blank each stock's predictions up to the last day its
        model was trained on (used when training the DQN on the training years).
    """
    from models.lstm_model import load_lstm_bundle, has_trained_model
    from services.feature_engineering import build_stock_features, FEATURE_COLUMNS
    from app.config import LSTM_SEQ_LENGTH

    predictions = pd.DataFrame(np.nan, index=price_df.index, columns=asset_names)
    used, outdated = [], 0

    for ticker in asset_names:
        if ticker not in price_df.columns or not has_trained_model(ticker):
            continue
        try:
            model, scaler, meta = load_lstm_bundle(ticker=ticker)
        except ValueError:
            outdated += 1
            continue
        except Exception as e:
            print(f"  Could not load LSTM for {ticker}: {e}")
            continue

        cols = meta.get("feature_columns", FEATURE_COLUMNS)
        seq_len = meta.get("seq_length", LSTM_SEQ_LENGTH)

        df = build_stock_features(price_df[ticker], regime_series)
        if len(df) < seq_len:
            continue

        X = scaler.transform(df[cols].values.astype(np.float64))
        windows = np.lib.stride_tricks.sliding_window_view(X, (seq_len, X.shape[1]))[:, 0]
        with torch.no_grad():
            out = model(torch.tensor(np.ascontiguousarray(windows), dtype=torch.float32)).squeeze(-1).numpy()

        # Align by date, not by position: window k ends on df.index[k + seq_len - 1]
        predictions.loc[df.index[seq_len - 1:], ticker] = out
        if out_of_sample_only and meta.get("train_end"):
            predictions.loc[:pd.Timestamp(meta["train_end"]), ticker] = np.nan
        used.append(ticker)

    if outdated:
        print(f"  Skipped {outdated} LSTM files saved in the old format; "
              f"retrain them with `python train_lstm.py --force`.")
    print(f"  LSTM predictions for {len(used)}/{len(asset_names)} assets")
    return predictions, used


def _signals(predictions):
    """+1 / -1 / 0 per asset and day from predicted next-day returns."""
    sig = np.where(predictions > SIGNAL_THRESHOLD, 1.0, np.where(predictions < -SIGNAL_THRESHOLD, -1.0, 0.0))
    return pd.DataFrame(sig, index=predictions.index, columns=predictions.columns).where(predictions.notna())


# ══════════════════════════════════════════════════════════════════
#  Stage 2 — HMM: Regime detection
# ══════════════════════════════════════════════════════════════════

def _get_regime_info(price_df, regime_proxy_series=None, detector=None):
    """
    Causal regime label for every date of price_df, from the saved NIFTY 50 HMM.

    Returns:
        regime: Series of labels (0 Bull, 1 Bear, 2 Sideways), NaN during warm-up
        transition_matrix: (3, 3) in label order, from training (no test data)
    """
    if detector is None:
        from services.regime_detection import load_regime_detector
        detector = load_regime_detector()
    if detector is None:
        raise RuntimeError("No saved regime model. Run `python train_hmm.py` first.")

    if regime_proxy_series is not None:
        close = regime_proxy_series.astype(float)
    else:
        # Equal-weight index of the stocks trading each day, as a NIFTY 50 stand-in
        close = (1 + price_df.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()

    regime = detector.regime_series(close).reindex(price_df.index, method="ffill")
    return regime, detector.labelled_transmat()


# ══════════════════════════════════════════════════════════════════
#  Stage 3 — DQN: Strategy controller
# ══════════════════════════════════════════════════════════════════

_DQN_CACHE = {}


def _load_dqn():
    """The saved DQN, or None if missing or saved with the old state layout."""
    from models.dqn_agent import DQNAgent, DQN_MODEL_PATH, STATE_VERSION, get_state_size
    if not os.path.exists(DQN_MODEL_PATH):
        return None
    if DQN_MODEL_PATH not in _DQN_CACHE:
        agent = None
        try:
            agent = DQNAgent.load(DQN_MODEL_PATH)
            agent.epsilon = 0.0  # pure exploitation at inference
            if getattr(agent, "state_version", 1) != STATE_VERSION or agent.state_size != get_state_size():
                print("  Saved DQN uses the old state layout; retrain it with train_dqn.py. "
                      "Using the rule-based strategy instead.")
                agent = None
        except Exception as e:
            print(f"  Could not load DQN ({e}); using the rule-based strategy.")
        _DQN_CACHE[DQN_MODEL_PATH] = agent
    return _DQN_CACHE[DQN_MODEL_PATH]


def _heuristic_strategy(regime_label, investor_type):
    regime_name = REGIME_LABELS.get(regime_label, "Sideways")
    if regime_name == "Bull":
        max_assets = 10 if investor_type == "Aggressive" else 8
    elif regime_name == "Bear":
        max_assets = 5 if investor_type == "Conservative" else 8
    else:
        max_assets = 8
    return {
        "risk_level": investor_type if investor_type in RISK_MAP else "Moderate",
        "max_assets": max_assets,
        "rebalance": True,
    }


def _get_dqn_strategy(expected_annual, regime_label, transition_matrix,
                       portfolio_state, investor_type, agent=None):
    """
    DQN strategy (risk level, number of stocks, rebalance or hold) from the
    LSTM expectations, the regime and the portfolio state; rule-based if no
    current DQN is saved.

    Returns: (strategy dict, True if the DQN chose it)
    """
    from models.dqn_agent import build_dqn_state, decode_action

    agent = agent or _load_dqn()
    if agent is None:
        return _heuristic_strategy(regime_label, investor_type), False

    state = build_dqn_state(expected_annual, regime_label, transition_matrix, **portfolio_state)
    return decode_action(agent.act_greedy(state)), True


# ══════════════════════════════════════════════════════════════════
#  Stage 4 — QAOA / SA: asset selection
# ══════════════════════════════════════════════════════════════════

def _qaoa_select(expected_returns, covariance_matrix, strategy, asset_names):
    """QAOA on the QUBO. expected_returns and covariance are both annual."""
    from models.qaoa_optimizer import qaoa_select_assets

    selection, selected_indices, _ = qaoa_select_assets(
        predicted_returns=expected_returns,
        cov_matrix=covariance_matrix,
        target_k=strategy["max_assets"],
        risk_aversion=RISK_MAP.get(strategy["risk_level"], 0.5),
        num_qaoa_layers=1,
    )
    return np.asarray(selection, dtype=int), [asset_names[i] for i in selected_indices], list(selected_indices)


def _sa_select(expected_returns, covariance_matrix, strategy, asset_names):
    """Simulated annealing on the same QUBO. Inputs are annual."""
    from models.sa_optimizer import sa_select_assets

    selection, selected_indices, _ = sa_select_assets(
        predicted_returns=expected_returns,
        cov_matrix=covariance_matrix,
        target_k=strategy["max_assets"],
        risk_aversion=RISK_MAP.get(strategy["risk_level"], 0.5),
        random_seed=0,
    )
    return np.asarray(selection, dtype=int), [asset_names[i] for i in selected_indices], list(selected_indices)


SELECTORS = {"qaoa": _qaoa_select, "sa": _sa_select}


# ══════════════════════════════════════════════════════════════════
#  Stage 5 — Markowitz: Weight allocation on selected assets
# ══════════════════════════════════════════════════════════════════

def _markowitz_allocate(hist_returns, expected_annual=None, target_return=None, risk_free=RISK_FREE_RATE):
    """
    Markowitz on the selected assets only.

    hist_returns: daily returns of the selected assets, up to the decision day
    expected_annual: annual expected return per selected asset (LSTM based)
    """
    if hist_returns.shape[1] == 1:
        return np.array([1.0]), float(expected_annual[0]) if expected_annual is not None else 0.0, \
            float(hist_returns.std().iloc[0] * np.sqrt(252))
    if target_return is not None:
        weights, exp_ret, exp_vol = optimize_for_target_return(
            hist_returns, target_return=target_return, risk_free_rate=risk_free,
            expected_returns=expected_annual)
    else:
        weights, exp_ret, exp_vol = optimize_portfolio(
            hist_returns, risk_free_rate=risk_free, expected_returns=expected_annual)
    return np.array(weights), float(exp_ret), float(exp_vol)


def _blend_within_selection(markowitz_w, selected_names, regime, lstm_signal, investor_type):
    """Blend Markowitz, regime and LSTM-tilt weights, all over the selected
    stocks only, so nothing goes to stocks the models did not pick."""
    from data.raw.asset_universe import ASSET_SECTOR

    opt_r, reg_r, lstm_r = BLEND_RATIOS.get(investor_type, BLEND_RATIOS["Moderate"])
    k = len(selected_names)
    sectors = [ASSET_SECTOR.get(a, "growth") for a in selected_names]

    regime_w = get_regime_target_weights(regime, k, asset_names=selected_names)

    lstm_w = np.ones(k)
    if lstm_signal > 0.1:      # bullish: lean to growth and banks
        lstm_w = np.array([0.12 if s == "growth" else 0.10 if s == "banking" else 0.04 for s in sectors])
    elif lstm_signal < -0.1:   # bearish: lean to defensives
        lstm_w = np.array([0.12 if s == "defensive" else 0.06 if s == "banking" else 0.04 for s in sectors])
    lstm_w = lstm_w / lstm_w.sum()

    blended = opt_r * markowitz_w + reg_r * regime_w + lstm_r * lstm_w
    return blended / blended.sum()


# ══════════════════════════════════════════════════════════════════
#  Walk-forward simulator (shared with DQN training)
# ══════════════════════════════════════════════════════════════════

def _nearest_psd(cov):
    """Pairwise covariances (stocks with different histories) may not form a
    valid covariance matrix; clip negative eigenvalues."""
    cov = (cov + cov.T) / 2
    vals, vecs = np.linalg.eigh(cov)
    return (vecs * np.clip(vals, 1e-10, None)) @ vecs.T


class Market:
    """Prices plus every model output, computed once for the whole period.
    All per-decision lookups go through inputs(i), which only reads data
    available before trading day i."""

    def __init__(self, price_df, regime, transition_matrix, predictions, lstm_assets):
        self.prices = price_df
        self.names = list(price_df.columns)
        self.returns = price_df.pct_change(fill_method=None).iloc[1:]  # row i: close i-1 → close i
        self.dates = self.returns.index
        self.regime = regime
        self.transition_matrix = transition_matrix
        self.predictions = predictions
        self.lstm_assets = lstm_assets
        self.aggregate_signal = _signals(predictions).mean(axis=1).fillna(0.0)
        self._ret = self.returns.values

    @classmethod
    def build(cls, price_df, regime_proxy_series=None, regime_detector=None, out_of_sample_only=False):
        print("\n[Stage 2] HMM — causal market regime (proxy: ^NSEI)...")
        regime, transmat = _get_regime_info(price_df, regime_proxy_series, regime_detector)
        print("\n[Stage 1] LSTM — next-day predictions for every asset and day...")
        predictions, used = _get_lstm_predictions(price_df, list(price_df.columns), regime, out_of_sample_only)
        return cls(price_df, regime, transmat, predictions, used)

    def first_decision_index(self, min_index=MIN_HISTORY_DAYS):
        i = max(min_index, MIN_HISTORY_DAYS)
        while i < len(self.dates) and pd.isna(self.regime.loc[self.dates[i - 1]]):
            i += 1
        return i

    def next_month_start(self, i):
        d = self.dates
        j = i + 1
        while j < len(d) and d[j].month == d[j - 1].month:
            j += 1
        return j

    def inputs(self, i):
        """Everything a decision before trading day i may use (data up to i-1)."""
        asof = self.dates[i - 1]
        hist = self.returns.iloc[max(0, i - LOOKBACK_DAYS):i]
        # Buyable: traded every day of the last MIN_HISTORY_DAYS and priced on asof
        ok = hist.iloc[-MIN_HISTORY_DAYS:].notna().all().values & self.prices.loc[asof].notna().values
        eligible = np.flatnonzero(ok)
        if len(eligible) == 0:
            raise ValueError(f"No stock has {MIN_HISTORY_DAYS} days of prices before {asof.date()}")
        hist_e = hist.iloc[:, eligible]
        cov = _nearest_psd(hist_e.cov(min_periods=MIN_HISTORY_DAYS).fillna(0).values * 252)

        recent = self.predictions.loc[:asof].iloc[-SIGNAL_LOOKBACK:, eligible].mean()
        exp_annual = recent.fillna(hist_e.mean()).values * 252  # history where no LSTM forecast

        reg = self.regime.loc[asof]
        return {
            "i": i, "asof": asof, "eligible": eligible, "hist": hist_e, "cov": cov,
            "exp_annual": exp_annual,
            "regime": int(reg) if pd.notna(reg) else SIDEWAYS,
            "signal": float(self.aggregate_signal.loc[asof]),
        }

    def allocate(self, inp, strategy, selector="qaoa", investor_type="Moderate", target_return=None):
        """Stages 4 and 5 plus the blend → full weight vector over all stocks."""
        eligible = inp["eligible"]
        names = [self.names[j] for j in eligible]
        strategy = dict(strategy, max_assets=min(strategy["max_assets"], len(eligible)))
        _, selected, sel_idx = SELECTORS[selector](inp["exp_annual"], inp["cov"], strategy, names)
        mk_w, exp_ret, exp_vol = _markowitz_allocate(
            inp["hist"][selected].dropna(), inp["exp_annual"][sel_idx], target_return)
        sel_w = _blend_within_selection(mk_w, selected, inp["regime"], inp["signal"], investor_type)

        weights = np.zeros(len(self.names))
        weights[eligible[sel_idx]] = sel_w
        mask = (weights > 0).astype(int)
        return weights, {"strategy": strategy, "mask": mask, "selected": selected,
                         "exp_ret": exp_ret, "exp_vol": exp_vol}


class PortfolioSim:
    """Monthly decide-then-trade loop over a Market.

        sim = PortfolioSim(market, start_index, 100000)
        while not sim.done:
            inp = sim.observe()
            result = sim.step(strategy_for(inp, sim.portfolio_state()), inp)
    """

    def __init__(self, market, start, principal, selector="qaoa", investor_type="Moderate",
                 target_return=None, record=True):
        self.m = market
        self.i = start
        self.start = start
        self.value = self.peak = float(principal)
        self.weights = np.zeros(len(market.names))
        self.last_rebalance = None
        self.selector, self.investor_type, self.target_return = selector, investor_type, target_return
        self.record = record
        self.values, self.allocations, self.last = [], [], {}

    @property
    def done(self):
        return self.i >= len(self.m.dates)

    def observe(self):
        return self.m.inputs(self.i)

    def portfolio_state(self):
        first = self.last_rebalance is None
        return {
            "cash_ratio": 1.0 if first else 0.0,
            "drawdown": self.value / self.peak - 1.0,
            "days_since_rebalance": 0 if first else self.i - self.last_rebalance,
        }

    def step(self, strategy, inp, end=None):
        """Apply the strategy at day i, then trade until the next month starts.
        Returns the daily portfolio returns of that stretch."""
        m = self.m
        if strategy["rebalance"] or self.last_rebalance is None:
            self.weights, self.last = m.allocate(inp, strategy, self.selector,
                                                 self.investor_type, self.target_return)
            self.last["weights"] = self.weights.copy()
            self.last_rebalance = self.i
        self.last["applied_strategy"] = strategy

        if self.record:
            date = m.dates[self.i]
            alloc = {"date": date.strftime("%Y-%m-%d"), "portfolio_value": round(self.value, 2)}
            for j, asset in enumerate(m.names):
                alloc[f"{asset}_weight"] = round(float(self.weights[j]) * 100, 2)
                alloc[f"{asset}_value"] = round(float(self.value * self.weights[j]), 2)
            self.allocations.append(alloc)

        end = min(end or m.next_month_start(self.i), len(m.dates))
        daily = []
        for t in range(self.i, end):
            day_ret = np.nan_to_num(m._ret[t])  # unpriced day (halt): no change
            port_ret = float(self.weights @ day_ret)
            self.value *= 1 + port_ret
            self.peak = max(self.peak, self.value)
            daily.append(port_ret)
            if self.record:
                self.values.append(self.value)
            if 1 + port_ret > 0:
                self.weights = self.weights * (1 + day_ret) / (1 + port_ret)
        self.i = end
        return np.array(daily)


# ══════════════════════════════════════════════════════════════════
#  Full Pipeline
# ══════════════════════════════════════════════════════════════════

def _investor(risk_tolerance, time_frame):
    from services.investor_profile import InvestorProfile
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
    return profile.calculate_risk_score(), profile.get_investor_type()


def _load_prices(price_df, regime_proxy_series):
    from app.config import DEFAULT_ASSETS, TEST_START
    from services.data_services import get_test_data, fetch_regime_proxy_data

    if price_df is None:
        price_df = get_test_data(DEFAULT_ASSETS)  # topped up to the latest close

    if regime_proxy_series is None:
        try:
            regime_proxy_series = fetch_regime_proxy_data(start=TEST_START)
        except Exception as e:
            print(f"Warning: Could not fetch regime proxy (^NSEI): {e}. Using an equal-weight index instead.")
    return price_df, regime_proxy_series


def run_pipeline(
    principal_amount: float = 100000,
    risk_tolerance: str = "medium",
    time_frame: int = 3,
    expected_return: float = None,
    price_df=None,
    regime_proxy_series=None,
    selector: str = "qaoa",
    regime_detector=None,
):
    """
    Walk-forward backtest of the 5-stage pipeline for Indian stocks.
    selector: "qaoa" (Stage 4 on a quantum simulator) or "sa" (simulated annealing).
    """
    risk_score, investor_type = _investor(risk_tolerance, time_frame)
    price_df, regime_proxy_series = _load_prices(price_df, regime_proxy_series)

    # Filter to time frame
    start_date = price_df.index[0]
    end_date = start_date + pd.DateOffset(years=time_frame)
    if end_date < price_df.index[-1]:
        price_df = price_df[:end_date]

    asset_names = list(price_df.columns)
    market = Market.build(price_df, regime_proxy_series, regime_detector)
    regime = market.regime

    # ── Walk forward ───────────────────────────────────────────────
    print(f"\n[Backtest] Walk-forward monthly rebalancing ({selector.upper()} selection)...")
    start = market.first_decision_index()
    if start >= len(market.dates) - 1:
        raise ValueError(f"Not enough price history: need more than {MIN_HISTORY_DAYS} trading days.")

    sim = PortfolioSim(market, start, principal_amount, selector, investor_type, expected_return)
    agent = _load_dqn()
    while not sim.done:
        inp = sim.observe()
        strategy, dqn_used = _get_dqn_strategy(inp["exp_annual"], inp["regime"], market.transition_matrix,
                                               sim.portfolio_state(), investor_type, agent)
        sim.step(strategy, inp)

    last = sim.last
    monthly_allocations = sim.allocations
    lstm_assets = market.lstm_assets
    aggregate_signal = market.aggregate_signal
    pv_series = pd.Series(sim.values, index=market.dates[start:])
    final_value = pv_series.iloc[-1]
    daily_values = [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)} for d, v in pv_series.items()]

    # ── Risk Metrics ───────────────────────────────────────────────
    risk_mgr = RiskManager()
    port_returns = pv_series.pct_change().dropna().values
    risk_metrics = risk_mgr.check_risk(pv_series.values, port_returns)

    # ── Regime + signal summaries over the backtest period ─────────
    period_regime = regime.loc[pv_series.index].dropna().astype(int)
    regime_distribution = {REGIME_LABELS[int(r)]: int(c) for r, c in period_regime.value_counts().sort_index().items()}
    current_regime = int(regime.dropna().iloc[-1])
    period_signal = aggregate_signal.loc[pv_series.index]

    prefix = "qaoa" if selector == "qaoa" else "sa"
    stage4 = ("QAOA (quantum asset selection)" if selector == "qaoa"
              else "SA-QUBO (classical asset selection via Simulated Annealing)")

    result = {
        "principal_amount": principal_amount,
        "risk_tolerance": risk_tolerance,
        "time_frame": time_frame,
        "expected_return": expected_return,

        "risk_score": risk_score,
        "investor_type": investor_type,

        "assets": asset_names,
        # Latest target portfolio (what the backtest holds after the last rebalance)
        "optimized_weights": {a: round(float(w), 4) for a, w in zip(asset_names, last["weights"])},
        "expected_annual_return": round(last["exp_ret"], 4),
        "expected_annual_volatility": round(last["exp_vol"], 4),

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
        "current_regime_label": REGIME_LABELS[current_regime],
        "regime_distribution": regime_distribution,

        "lstm_used": bool(lstm_assets),
        "lstm_models_used": len(lstm_assets),
        "lstm_signal": {
            "bullish_days": int((period_signal > 0).sum()),
            "bearish_days": int((period_signal < 0).sum()),
            "neutral_days": int((period_signal == 0).sum()),
        },

        "dqn_strategy": last["strategy"],
        "dqn_used": dqn_used,
        f"{prefix}_selected_assets": last["selected"],
        f"{prefix}_selection_mask": last["mask"].tolist(),

        "monthly_allocations": monthly_allocations,
        "portfolio_values": daily_values,

        "data_start": str(pv_series.index[0].date()),
        "data_end": str(pv_series.index[-1].date()),

        "pipeline_type": "quantum_qaoa" if selector == "qaoa" else "classical_sa",
        "pipeline_stages": [
            "LSTM (per-asset return prediction)",
            "HMM (regime detection)",
            "DQN (strategy controller)",
            stage4,
            "Markowitz (weight allocation)",
        ],
    }
    return result


def run_user_pipeline(principal_amount: float = 100000, risk_tolerance: str = "medium",
                      time_frame: int = 3, expected_return: float = None,
                      price_df=None, regime_proxy_series=None, regime_detector=None):
    """Pipeline with QAOA asset selection (Stage 4)."""
    return run_pipeline(principal_amount, risk_tolerance, time_frame, expected_return,
                        price_df, regime_proxy_series, selector="qaoa", regime_detector=regime_detector)
