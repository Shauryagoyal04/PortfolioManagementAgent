"""Shared synthetic market and small trained models for the tests.
Nothing here is downloaded; no file under models/saved is read or written."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import models.lstm_model as lstm_model
import models.dqn_agent as dqn_agent
import train_lstm
from models.regime_model import MarketRegimeDetector


def _dates(n, start="2019-01-01"):
    return pd.bdate_range(start, periods=n)


def _proxy(n=900, seed=0):
    """Index with alternating calm-up and jumpy-down spells."""
    rng = np.random.default_rng(seed)
    rets = []
    while len(rets) < n:
        rets += list(rng.normal(0.0012, 0.006, 120)) + list(rng.normal(-0.0020, 0.020, 60))
    return pd.Series(1000 * np.cumprod(1 + np.array(rets[:n])), index=_dates(n), name="Close")


def _prices(proxy, n_assets=24, seed=1):
    rng = np.random.default_rng(seed)
    mret = proxy.pct_change().fillna(0).values
    cols = {}
    for k in range(n_assets):
        beta = rng.uniform(0.6, 1.4)
        r = beta * mret + rng.normal(0.0002 * (k % 5 - 2), 0.012, len(proxy))
        cols[f"S{k:02d}.NS"] = 100 * np.cumprod(1 + r)
    return pd.DataFrame(cols, index=proxy.index)


@pytest.fixture(autouse=True)
def no_saved_dqn(tmp_path, monkeypatch):
    """Tests use the rule-based strategy unless they save a DQN themselves."""
    from app import run_pipeline
    monkeypatch.setattr(dqn_agent, "DQN_MODEL_PATH", str(tmp_path / "dqn_agent.pt"))
    run_pipeline._DQN_CACHE.clear()
    yield
    run_pipeline._DQN_CACHE.clear()


@pytest.fixture(scope="session")
def market():
    proxy = _proxy()
    return proxy, _prices(proxy)


@pytest.fixture(scope="session")
def detector(market):
    proxy, _ = market
    det = MarketRegimeDetector()
    det.train(pd.DataFrame({"Close": proxy.iloc[:400]}))
    return det


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory, market, detector):
    """Train real (small) LSTMs for three stocks into a temp folder."""
    proxy, prices = market
    d = tmp_path_factory.mktemp("saved")
    old = lstm_model.MODELS_DIR
    lstm_model.MODELS_DIR = str(d)
    regime = detector.regime_series(proxy)
    train_part = prices.iloc[:500]
    orig_load = train_lstm.load_stock_data
    train_lstm.load_stock_data = lambda name: pd.DataFrame(
        {"Date": train_part.index, "Close": train_part[name.replace("_train", "")].values})
    try:
        for t in ["S00.NS", "S01.NS", "S02.NS"]:
            assert train_lstm.train_single_stock(t, force_retrain=True, regime=regime)
        yield d
    finally:
        train_lstm.load_stock_data = orig_load
        lstm_model.MODELS_DIR = old
