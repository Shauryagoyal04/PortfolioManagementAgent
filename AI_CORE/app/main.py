"""
FastAPI backend for the Portfolio Management Agent.
Run: uvicorn app.main:app --reload  (from AI_CORE directory)
"""

import sys
import os

# Ensure AI_CORE root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np

from app.config import DEFAULT_ASSETS
from services.investor_profile import InvestorProfile
from services.data_services import fetch_multi_asset_data, load_multi_asset_data, fetch_stock_data
from services.feature_engineering import add_features
from services.regime_detection import detect_market_regime
from services.risk_manager import RiskManager, calculate_sharpe, calculate_max_drawdown
from services.portfolio_backtest import backtest_portfolio
from services.rebalancer import should_rebalance, get_regime_target_weights

from models.portfolio_optimizer import optimize_portfolio
from models.regime_model import MarketRegimeDetector

import pandas as pd

app = FastAPI(title="Portfolio Management Agent API", version="1.0.0")

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ─────────────────────────────────────

class InvestorProfileRequest(BaseModel):
    risk_tolerance: str  # low, medium, high
    investment_horizon: int  # years
    income_level: str  # low, medium, high
    liquidity_need: str  # low, medium, high


class PipelineRequest(BaseModel):
    assets: Optional[list] = None
    fetch_new_data: bool = False
    use_rl: bool = False


class PortfolioRequest(BaseModel):
    principal_amount: float = 10000
    risk_tolerance: str = "medium"       # low, medium, high
    time_frame: int = 5                  # years
    expected_return: Optional[float] = None


# ── Endpoints ─────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "message": "Portfolio Management Agent API"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/investor-profile")
def investor_profile(req: InvestorProfileRequest):
    """Compute investor risk profile."""

    profile = InvestorProfile(
        risk_tolerance=req.risk_tolerance,
        investment_horizon=req.investment_horizon,
        income_level=req.income_level,
        liquidity_need=req.liquidity_need,
    )

    return {
        "risk_score": profile.calculate_risk_score(),
        "investor_type": profile.get_investor_type(),
    }


@app.post("/api/fetch-data")
def fetch_data(req: PipelineRequest):
    """Fetch market data for the given assets."""

    assets = req.assets or DEFAULT_ASSETS

    try:
        price_df = fetch_multi_asset_data(assets)
        return {
            "status": "success",
            "shape": list(price_df.shape),
            "assets": list(price_df.columns),
            "start_date": str(price_df.index[0]),
            "end_date": str(price_df.index[-1]),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/optimize")
def optimize(req: PipelineRequest):
    """Run portfolio optimization."""

    try:
        price_df = load_multi_asset_data()
    except FileNotFoundError:
        assets = req.assets or DEFAULT_ASSETS
        price_df = fetch_multi_asset_data(assets)

    returns = price_df.pct_change().dropna()
    weights, expected_ret, expected_vol = optimize_portfolio(returns)

    return {
        "assets": list(price_df.columns),
        "weights": {asset: round(float(w), 4) for asset, w in zip(price_df.columns, weights)},
        "expected_annual_return": round(float(expected_ret), 4),
        "expected_annual_volatility": round(float(expected_vol), 4),
        "sharpe_ratio": round(float((expected_ret - 0.02) / (expected_vol + 1e-9)), 4),
    }


@app.get("/api/regime")
def regime():
    """Detect current market regime."""

    try:
        price_df = load_multi_asset_data()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No data found. Fetch data first via /api/fetch-data.")

    regime_df = pd.DataFrame({"Close": price_df.iloc[:, 0]})
    regime_df = detect_market_regime(regime_df)

    regimes = regime_df["regime"].values

    regime_labels = {0: "Bull", 1: "Bear", 2: "Sideways"}
    current = int(regimes[-1])

    unique, counts = np.unique(regimes, return_counts=True)
    distribution = {regime_labels.get(int(r), f"State {r}"): int(c) for r, c in zip(unique, counts)}

    return {
        "current_regime": current,
        "current_regime_label": regime_labels.get(current, f"State {current}"),
        "distribution": distribution,
    }


@app.post("/api/backtest")
def backtest(req: PipelineRequest):
    """Backtest with optimized weights."""

    try:
        price_df = load_multi_asset_data()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No data found. Fetch data first.")

    returns = price_df.pct_change().dropna()
    weights, _, _ = optimize_portfolio(returns)

    portfolio_values, results = backtest_portfolio(price_df, weights)

    return {
        "weights": {asset: round(float(w), 4) for asset, w in zip(price_df.columns, weights)},
        "results": {k: round(float(v), 4) for k, v in results.items()},
        "portfolio_values": portfolio_values.tolist()[-100:],  # last 100 data points
    }


@app.get("/api/risk")
def risk_assessment():
    """Get risk metrics for the current portfolio."""

    try:
        price_df = load_multi_asset_data()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No data found. Fetch data first.")

    returns = price_df.pct_change().dropna()
    weights, _, _ = optimize_portfolio(returns)

    portfolio_values, _ = backtest_portfolio(price_df, weights)
    port_returns = portfolio_values.pct_change().dropna().values

    risk_mgr = RiskManager()
    metrics = risk_mgr.check_risk(portfolio_values.values, port_returns)

    return {
        "sharpe_ratio": round(metrics["sharpe_ratio"], 4),
        "max_drawdown": round(metrics["max_drawdown"], 4),
        "var_95": round(metrics["var_95"], 6),
        "volatility": round(metrics["volatility"], 4),
        "risk_ok": metrics["risk_ok"],
        "breaches": metrics["breaches"],
    }


@app.post("/api/portfolio")
def portfolio_analysis(req: PortfolioRequest):
    """
    Run full portfolio analysis with user-specific parameters.
    Returns capital gain, monthly allocations, portfolio values, risk metrics.
    """
    from app.run_pipeline import run_user_pipeline

    try:
        results = run_user_pipeline(
            principal_amount=req.principal_amount,
            risk_tolerance=req.risk_tolerance,
            time_frame=req.time_frame,
            expected_return=req.expected_return,
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/pipeline")
def full_pipeline(req: PipelineRequest):
    """Run the full 5-stage pipeline and return results."""

    from app.run_pipeline import run_user_pipeline

    try:
        results = run_user_pipeline(
            principal_amount=100000,
            risk_tolerance="medium",
            time_frame=3,
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/portfolio/classical")
def portfolio_classical(req: PortfolioRequest):
    """
    Run the classical SA-QUBO pipeline (no Qiskit / no quantum circuits).
    Stage 4 uses Simulated Annealing to solve the same QUBO as QAOA.
    """
    from app.run_pipeline_classical import run_classical_pipeline

    try:
        results = run_classical_pipeline(
            principal_amount=req.principal_amount,
            risk_tolerance=req.risk_tolerance,
            time_frame=req.time_frame,
            expected_return=req.expected_return,
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/portfolio/compare")
def portfolio_compare(req: PortfolioRequest):
    """
    Run both pipelines (QAOA and classical SA-QUBO) and return a side-by-side
    comparison of selected assets and key performance metrics.
    """
    import traceback
    from app.run_pipeline import run_user_pipeline
    from app.run_pipeline_classical import run_classical_pipeline
    from app.config import DEFAULT_ASSETS, TEST_START
    from services.data_services import load_test_data, fetch_test_data, fetch_regime_proxy_data

    # ── Load shared data once for both pipelines ───────────────────
    try:
        _price_df = load_test_data()
        _available = [a for a in DEFAULT_ASSETS if a in _price_df.columns]
        if len(_available) < len(DEFAULT_ASSETS) * 0.5:
            _price_df = fetch_test_data(DEFAULT_ASSETS)
        else:
            _price_df = _price_df[[c for c in _price_df.columns if c in DEFAULT_ASSETS]]
    except FileNotFoundError:
        _price_df = fetch_test_data(DEFAULT_ASSETS)

    try:
        _regime_proxy = fetch_regime_proxy_data(start=TEST_START)
    except Exception:
        _regime_proxy = None

    try:
        qaoa_result = run_user_pipeline(
            principal_amount=req.principal_amount,
            risk_tolerance=req.risk_tolerance,
            time_frame=req.time_frame,
            expected_return=req.expected_return,
            price_df=_price_df,
            regime_proxy_series=_regime_proxy,
        )
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[ERROR] QAOA pipeline failed:\n{tb}")
        raise HTTPException(status_code=500, detail=f"QAOA pipeline failed: {e}")

    try:
        sa_result = run_classical_pipeline(
            principal_amount=req.principal_amount,
            risk_tolerance=req.risk_tolerance,
            time_frame=req.time_frame,
            expected_return=req.expected_return,
            price_df=_price_df,
            regime_proxy_series=_regime_proxy,
        )
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[ERROR] Classical pipeline failed:\n{tb}")
        raise HTTPException(status_code=500, detail=f"Classical pipeline failed: {e}")

    try:
        comparison = {
            "selected_assets_qaoa": qaoa_result.get("qaoa_selected_assets", []),
            "selected_assets_sa":   sa_result.get("sa_selected_assets", []),
            "sharpe_qaoa":          qaoa_result["risk_metrics"]["sharpe_ratio"],
            "sharpe_sa":            sa_result["risk_metrics"]["sharpe_ratio"],
            "total_return_pct_qaoa": qaoa_result["total_return_pct"],
            "total_return_pct_sa":   sa_result["total_return_pct"],
            "final_value_qaoa":     qaoa_result["final_portfolio_value"],
            "final_value_sa":       sa_result["final_portfolio_value"],
            "max_drawdown_qaoa":    qaoa_result["risk_metrics"]["max_drawdown"],
            "max_drawdown_sa":      sa_result["risk_metrics"]["max_drawdown"],
        }
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[ERROR] Comparison dict failed:\n{tb}")
        raise HTTPException(status_code=500, detail=f"Comparison failed: {e}")

    return {
        "qaoa_pipeline": qaoa_result,
        "classical_sa_pipeline": sa_result,
        "comparison": comparison,
    }