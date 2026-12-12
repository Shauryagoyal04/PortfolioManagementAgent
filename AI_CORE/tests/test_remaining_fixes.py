"""
Tests for the second round: LSTM training loop, DQN state and training on
the real pipeline, no back-filled prices, data top-up, one risk-free rate.

Run from AI_CORE:  .venv/bin/python -m pytest tests -q
"""

import numpy as np
import pandas as pd
import pytest
import torch

import models.dqn_agent as dqn_agent
import models.lstm_model as lstm_model
import services.data_services as ds
import train_lstm
import train_dqn
from app import run_pipeline as rp
from app.config import RISK_FREE_RATE
from conftest import _proxy, _prices


# ── LSTM training loop ────────────────────────────────────────────

def test_early_stopping_keeps_best_epoch():
    torch.manual_seed(0)
    X = torch.randn(400, 20, 6)
    y = 0.01 * X[:, -1, 0] + 0.001 * torch.randn(400)
    model = lstm_model.LSTMModel(input_size=6)
    info = train_lstm.fit_model(model, X[:300], y[:300], X[300:], y[300:],
                                epochs=60, patience=5, verbose=False)
    assert info["best_epoch"] <= info["epochs_run"] <= 60
    val = torch.nn.MSELoss()(train_lstm._predict(model, X[300:]), y[300:]).item()
    assert val == pytest.approx(info["val_mse"], rel=1e-4)  # weights of the best epoch


def test_saved_model_reports_held_out_metrics(models_dir):
    _, _, meta = lstm_model.load_lstm_bundle("S00.NS")
    v = meta["validation"]
    assert {"mse", "baseline_mse", "beats_baseline", "best_epoch"} <= set(v)
    assert meta["train_end"] < meta["test_start"]


# ── DQN ───────────────────────────────────────────────────────────

def test_dqn_state_size_does_not_depend_on_universe():
    t = np.eye(3)
    s1 = dqn_agent.build_dqn_state(np.random.randn(7), 0, t)
    s2 = dqn_agent.build_dqn_state(np.random.randn(262), 1, t, 0.0, -0.1, 30)
    assert len(s1) == len(s2) == dqn_agent.get_state_size() == dqn_agent.get_state_size(262)


def test_old_dqn_file_falls_back_to_rules(tmp_path, monkeypatch):
    path = tmp_path / "old.pt"
    old = dqn_agent.DQNAgent(state_size=277)
    torch.save({"state_size": 277, "action_size": dqn_agent.NUM_ACTIONS,
                "q_network": old.q_network.state_dict(),
                "target_network": old.target_network.state_dict(), "epsilon": 0.1}, path)
    monkeypatch.setattr(dqn_agent, "DQN_MODEL_PATH", str(path))
    rp._DQN_CACHE.clear()
    strategy, used = rp._get_dqn_strategy(np.zeros(10), 0, np.eye(3), {}, "Moderate")
    assert not used and strategy["rebalance"]


def test_dqn_trains_on_pipeline_and_drives_backtest(models_dir, market, detector, tmp_path, monkeypatch):
    proxy, prices = market
    m = rp.Market.build(prices.iloc[:520], proxy.iloc[:520], detector, out_of_sample_only=True)
    # the LSTMs were trained on rows < 500; their in-sample days are blanked
    _, _, meta = lstm_model.load_lstm_bundle("S00.NS")
    assert m.predictions.loc[:meta["train_end"], "S00.NS"].isna().all()

    full = rp.Market.build(prices, proxy, detector)
    agent = train_dqn.train_dqn(num_episodes=4, episode_months=3, market=full, save=False)
    path = tmp_path / "dqn.pt"
    agent.save(str(path))
    monkeypatch.setattr(dqn_agent, "DQN_MODEL_PATH", str(path))
    rp._DQN_CACHE.clear()

    res = rp.run_pipeline(time_frame=10, price_df=prices, regime_proxy_series=proxy,
                          selector="sa", regime_detector=detector)
    assert res["dqn_used"]
    held = [a for a, w in res["optimized_weights"].items() if w > 0]
    assert len(held) == res["dqn_strategy"]["max_assets"]


def test_reward_uses_monthly_units():
    flat = np.full(22, RISK_FREE_RATE / 252)
    assert train_dqn.compute_reward(flat + 1e-4 * np.tile([1, -1], 11), 0.0) == pytest.approx(0, abs=0.2)
    assert train_dqn.compute_reward(np.full(21, 0.001), -0.20) < train_dqn.compute_reward(np.full(21, 0.001), 0.0)


# ── data ──────────────────────────────────────────────────────────

def test_no_backfill_and_old_cache_cleaned():
    idx = pd.bdate_range("2024-01-01", periods=12)
    raw = pd.DataFrame({"A": [np.nan] * 6 + [10, 11, 12, 13, 14, 15.0],
                        "B": [1, 2, np.nan, 3, 4, 5, 6, 7, 8, 9, 10, 11.0]}, index=idx)
    clean = ds.clean_price_frame(raw)
    assert clean["A"].iloc[:6].isna().all()        # not invented before listing
    assert clean["B"].iloc[2] == 2                 # one-day gap carried
    old_cache = raw.ffill().bfill()                # what older versions wrote
    assert ds._undo_backfill(old_cache)["A"].iloc[:5].isna().all()


def test_late_listing_is_not_bought_before_it_trades(market, detector):
    proxy, prices = market
    p = prices.copy()
    listing = p.index[400]
    p.loc[p.index < listing, "S05.NS"] = np.nan
    p["S05.NS"] *= 0.5  # make it look attractive once it trades
    res = rp.run_pipeline(time_frame=10, price_df=p, regime_proxy_series=proxy,
                          selector="sa", regime_detector=detector)
    for a in res["monthly_allocations"]:
        if pd.Timestamp(a["date"]) <= listing + pd.tseries.offsets.BDay(rp.MIN_HISTORY_DAYS):
            assert a["S05.NS_weight"] == 0


def test_refresh_joins_dividend_adjusted_history(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "DATA_DIR", str(tmp_path))
    idx = pd.bdate_range("2025-01-01", periods=30)
    old = pd.DataFrame({"X.NS": np.linspace(100, 129, 30)}, index=idx)
    old.to_csv(tmp_path / "multi_asset_test.csv")
    # new download: everything 2% lower (a dividend adjusted the history), 5 new days
    idx2 = pd.bdate_range(idx[-10], periods=15)
    new = pd.DataFrame({"X.NS": np.concatenate([np.linspace(120, 129, 10), [130, 131, 132, 133, 134]]) * 0.98},
                       index=idx2)
    monkeypatch.setattr(ds, "_download_closes", lambda t, s, e: new)
    out = ds.refresh_test_data(["X.NS"])
    assert out.index[-1] == idx2[-1]
    r = out["X.NS"].pct_change().dropna()
    assert r.min() > 0 and r.max() < 0.02          # no artificial jump at the join
    assert (out.index.to_series().diff().dropna() > pd.Timedelta(0)).all()


def test_fetch_end_is_not_hard_coded():
    import datetime
    assert ds.fetch_end_date() > datetime.date.today().isoformat()


# ── one risk-free rate ────────────────────────────────────────────

def test_sharpe_uses_configured_rate():
    from services.risk_manager import calculate_sharpe
    r = RISK_FREE_RATE / 252 + 0.01 * np.tile([1, -1], 1000)  # earns exactly the risk-free rate
    assert calculate_sharpe(r) == pytest.approx(0, abs=1e-6)
    assert calculate_sharpe(r, risk_free_rate=0.0) > 0.4
    import inspect
    from models import portfolio_optimizer as po
    assert inspect.signature(po.optimize_portfolio).parameters["risk_free_rate"].default == RISK_FREE_RATE
