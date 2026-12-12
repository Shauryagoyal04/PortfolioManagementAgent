"""
Tests for the result-changing bugs: next-day label, newest day kept, saved
scaler, QUBO cardinality, regime labels and causality, date alignment of LSTM
predictions, no look-ahead in the backtest, and blending only within the picks.

All data here is synthetic; nothing is downloaded.
Run from AI_CORE:  .venv/bin/python -m pytest tests -q
"""

import os
import sys
from itertools import product

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.feature_engineering import add_features, build_stock_features, FEATURE_COLUMNS
from models.qaoa_optimizer import build_qubo_matrix, qaoa_select_assets
from models.sa_optimizer import sa_select_assets
from models.regime_model import BULL, BEAR
import models.lstm_model as lstm_model
import train_lstm
from app.run_pipeline import run_pipeline, _get_lstm_predictions


from conftest import _proxy, _prices  # noqa: F401  (fixtures: market, detector, models_dir)


# ── features and labels ───────────────────────────────────────────

def test_newest_day_is_kept_with_no_label(market):
    _, prices = market
    df = add_features(pd.DataFrame({"Close": prices["S00.NS"]}))
    assert df.index[-1] == prices.index[-1]
    assert np.isnan(df["Target"].iloc[-1])
    # Target on day t is the return of day t+1
    assert df["Target"].iloc[-2] == pytest.approx(df["Return"].iloc[-1])


def test_price_level_features_are_ratios(market):
    _, prices = market
    df = add_features(pd.DataFrame({"Close": prices["S00.NS"] * 50}))
    df2 = add_features(pd.DataFrame({"Close": prices["S00.NS"]}))
    # Scaling the price level must not change any model input
    for col in ["Return", "MA_10_ratio", "MA_50_ratio", "Volatility", "RSI"]:
        np.testing.assert_allclose(df[col].values, df2[col].values, rtol=1e-9, atol=1e-9)


def test_sequence_label_is_the_day_after_the_window():
    feats = np.arange(30, dtype=float).reshape(-1, 1)   # row r holds the value r
    targets = np.arange(30, dtype=float) + 1000          # label of row r is 1000 + r
    X, y = train_lstm.create_sequences(feats, targets, 20)
    assert len(X) == 11
    for x, label in zip(X, y):
        last_row = int(x[-1, 0])
        assert label == 1000 + last_row  # the next-day return of the window's last day


# ── QUBO ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("k", [2, 3, 5, 8])
def test_qubo_optimum_holds_exactly_k(k):
    rng = np.random.default_rng(k)
    n = 10
    R = rng.uniform(0.0, 0.4, n)                       # annual
    A = rng.normal(0, 0.15, (n, n))
    C = A @ A.T + np.eye(n) * 0.02                     # annual covariance
    Q = build_qubo_matrix(R, C, risk_aversion=0.5, target_k=k)
    best = min(product([0, 1], repeat=n), key=lambda z: np.array(z) @ Q @ np.array(z))
    assert sum(best) == k


def test_selectors_return_k_assets():
    rng = np.random.default_rng(3)
    n = 30
    R = rng.uniform(0.0, 0.4, n)
    A = rng.normal(0, 0.1, (n, n))
    C = A @ A.T + np.eye(n) * 0.02
    for k in (5, 8, 10):
        sel, idx, _ = sa_select_assets(R, C, target_k=k, random_seed=0)
        assert len(idx) == k
        sel, idx, _ = qaoa_select_assets(R, C, target_k=k)
        assert len(idx) == k == int(sel.sum())


# ── regime ───────────────────────────────────────────────────────

def test_regime_labels_follow_mean_return(detector, market):
    proxy, _ = market
    reg = detector.regime_series(proxy)
    r = proxy.pct_change().reindex(reg.index)
    assert r[reg == BULL].mean() > r[reg == BEAR].mean()


def test_regime_is_causal(detector, market):
    proxy, _ = market
    full = detector.regime_series(proxy)
    cut = proxy.index[600]
    part = detector.regime_series(proxy.loc[:cut])
    pd.testing.assert_series_equal(full.loc[:cut], part)


# ── LSTM files and prediction alignment ───────────────────────────

def test_model_file_carries_scaler(models_dir):
    model, scaler, meta = lstm_model.load_lstm_bundle("S00.NS")
    assert scaler is not None and meta["feature_columns"] == FEATURE_COLUMNS
    assert lstm_model.has_current_model("S00.NS")


def test_old_model_file_is_refused(tmp_path, models_dir):
    path = tmp_path / "old.pt"
    m = lstm_model.LSTMModel(input_size=6)
    torch.save({"input_size": 6, "hidden_size": 64, "num_layers": 2, "state_dict": m.state_dict()}, path)
    with pytest.raises(ValueError):
        lstm_model.load_lstm_bundle(path=str(path))


def test_predictions_are_aligned_by_date(models_dir, market, detector):
    proxy, prices = market
    regime = detector.regime_series(proxy).reindex(prices.index, method="ffill")
    preds, used = _get_lstm_predictions(prices, list(prices.columns), regime)
    assert set(used) == {"S00.NS", "S01.NS", "S02.NS"}

    model, scaler, meta = lstm_model.load_lstm_bundle("S01.NS")
    feats = build_stock_features(prices["S01.NS"], regime)
    day = feats.index[300]
    window = scaler.transform(feats.loc[:day, FEATURE_COLUMNS].values[-20:])
    with torch.no_grad():
        expected = model(torch.tensor(window[None], dtype=torch.float32)).item()
    assert preds.loc[day, "S01.NS"] == pytest.approx(expected, rel=1e-5, abs=1e-7)
    # the first prediction is on the 20th usable day, not earlier
    assert preds["S01.NS"].first_valid_index() == feats.index[19]


# ── backtest ─────────────────────────────────────────────────────

def _run(prices, proxy, detector):
    return run_pipeline(principal_amount=100000, risk_tolerance="medium", time_frame=10,
                        price_df=prices, regime_proxy_series=proxy, selector="sa",
                        regime_detector=detector)


@pytest.mark.parametrize("n_assets", [24, 6])
def test_backtest_has_no_lookahead(models_dir, market, detector, n_assets):
    # With 6 stocks every stock is held, so the LSTM forecasts drive the weights
    proxy, prices = market
    prices = prices.iloc[:, :n_assets]
    base = _run(prices, proxy, detector)

    # Rewrite everything after the cut-off, which is the last close before a
    # monthly decision. That decision, and all before it, must not change.
    idx = prices.index
    i = next(j for j in range(650, len(idx)) if idx[j].month != idx[j - 1].month)
    cut, decision_day = idx[i - 1], idx[i]
    rng = np.random.default_rng(99)
    shock = pd.Series(np.cumprod(1 + rng.normal(0, 0.03, (prices.index > cut).sum())), index=prices.index[prices.index > cut])
    prices2 = prices.copy()
    prices2.loc[prices.index > cut] = prices.loc[prices.index > cut].mul(shock, axis=0)
    proxy2 = proxy.copy()
    proxy2.loc[proxy.index > cut] = proxy.loc[proxy.index > cut] * shock
    other = _run(prices2, proxy2, detector)

    a = [m for m in base["monthly_allocations"] if pd.Timestamp(m["date"]) <= decision_day]
    b = [m for m in other["monthly_allocations"] if pd.Timestamp(m["date"]) <= decision_day]
    assert a[-1]["date"] == decision_day.strftime("%Y-%m-%d")
    assert len(a) >= 5 and a == b
    va = [v for v in base["portfolio_values"] if pd.Timestamp(v["date"]) <= cut]
    vb = [v for v in other["portfolio_values"] if pd.Timestamp(v["date"]) <= cut]
    assert va == vb
    assert base["final_portfolio_value"] != other["final_portfolio_value"]


def test_money_stays_in_selected_stocks(models_dir, market, detector):
    proxy, prices = market
    res = _run(prices, proxy, detector)
    k = res["dqn_strategy"]["max_assets"]
    held = [a for a, w in res["optimized_weights"].items() if w > 0]
    assert sorted(held) == sorted(res["sa_selected_assets"]) and len(held) == k
    for m in res["monthly_allocations"]:
        weights = [v for key, v in m.items() if key.endswith("_weight")]
        assert sum(w > 0 for w in weights) <= 12
        assert sum(weights) == pytest.approx(100, abs=0.5)
    assert res["lstm_models_used"] == 3
