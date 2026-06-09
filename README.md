# QuantEdge AI — Portfolio Research Terminal

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Next.js](https://img.shields.io/badge/Next.js-16-black?logo=next.js)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)
![Qiskit](https://img.shields.io/badge/Qiskit-Quantum-6929C4?logo=ibm)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-green)

> An AI-powered portfolio construction and backtesting platform that combines deep learning, reinforcement learning, quantum optimization, and classical finance to build regime-aware portfolios across NSE-listed equities.

---

## Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Features](#features)
4. [Technology Stack](#technology-stack)
5. [Project Structure](#project-structure)
6. [Prerequisites](#prerequisites)
7. [Installation & Setup](#installation--setup)
8. [Training Models](#training-models)
9. [Running the Application](#running-the-application)
10. [Usage Walkthrough](#usage-walkthrough)
11. [API Reference](#api-reference)
12. [Data](#data)
13. [Model Details](#model-details)
14. [Configuration](#configuration)
15. [Contributing](#contributing)
16. [License](#license)

---

## Overview

**QuantEdge AI** is a full-stack portfolio research terminal that automates the entire quantitative investment workflow — from raw market data to a fully allocated, backtested portfolio — using a five-stage hybrid AI pipeline.

The system fetches historical price data for up to **262 NSE (Nifty 500) stocks**, engineers technical features, forecasts per-asset returns using **LSTM neural networks**, identifies the current **market regime** via a Hidden Markov Model, selects strategy parameters through a **Deep Q-Network (DQN)** reinforcement learning agent, picks an optimal asset subset using **Quantum Approximate Optimization Algorithm (QAOA)** or its classical Simulated Annealing fallback, and finally allocates capital weights via **Markowitz mean-variance optimization**. Results are backtested out-of-sample from 2021 onward and presented through an interactive **Next.js** dashboard.

The platform is designed for quantitative researchers, portfolio managers, and students exploring the intersection of machine learning, reinforcement learning, and quantum computing in the context of financial optimization.

---

## System Architecture

### 5-Stage Optimization Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER INPUT                                   │
│         Capital (₹) │ Risk Tolerance │ Investment Horizon           │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 1 — LSTM  (Return Forecasting)                               │
│  Per-stock sequence models predict next-day expected returns        │
│  Input: 20-day window of price, MA, RSI, MACD, volatility, regime  │
└────────────────────────────┬────────────────────────────────────────┘
                             │
           ┌─────────────────┴──────────────────┐
           ▼                                    ▼
┌─────────────────────────┐       ┌─────────────────────────────────┐
│  STAGE 2 — HMM           │       │         Predicted Returns        │
│  (Regime Detection)      │       │         (per asset)             │
│  Gaussian HMM on Nifty50 │       └────────────────┬────────────────┘
│  Bull / Bear / Sideways  │                        │
└────────────┬────────────┘                        │
             │                                     │
             └──────────────┬──────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 3 — DQN  (Strategy Parameter Selection)                      │
│  RL agent selects: risk level, max assets to hold, rebalance flag   │
│  Action space: 3 risk levels × 4 cardinalities × 2 rebalance = 24  │
└────────────────────────────┬────────────────────────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
┌───────────────────────┐     ┌─────────────────────────────────────┐
│  STAGE 4A — QAOA       │  OR │  STAGE 4B — Simulated Annealing     │
│  (Quantum Asset Select)│     │  (Classical Asset Selection)        │
│  QUBO → Qiskit QAOA   │     │  QUBO → SA with temperature sched.  │
│  ≤10 qubits; brute-   │     │  Drop-in alternative for QAOA       │
│  force fallback        │     │                                     │
└──────────┬────────────┘     └──────────────┬──────────────────────┘
           └──────────────────┬──────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 5 — MARKOWITZ  (Weight Allocation)                           │
│  Mean-variance optimization on selected assets                      │
│  Maximizes Sharpe ratio; outputs final portfolio weights            │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  BACKTEST (2021 → present)                                          │
│  Simulate portfolio growth; monthly rebalancing; risk metrics       │
│  Output: final value, Sharpe, max drawdown, VaR, equity curve       │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  NEXT.JS FRONTEND                                                   │
│  Live ticker tape │ Allocation pie │ Growth chart │ Regime strip    │
│  Results / Analysis / Compare (QAOA vs SA) pages                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Features

- **LSTM Return Forecasting** — Individual LSTM models trained per stock on 15+ years of data; captures idiosyncratic asset dynamics.
- **HMM Regime Detection** — Gaussian Hidden Markov Model on Nifty 50 returns classifies the market as Bull, Bear, or Sideways; portfolio tilts accordingly.
- **DQN Strategy Control** — A Deep Q-Network learns optimal strategy parameters (risk level, cardinality, rebalance trigger) from historical simulation episodes.
- **QAOA Quantum Asset Selection** — Solves a Quadratic Unconstrained Binary Optimization (QUBO) problem via Qiskit QAOA; selects the best asset subset subject to a cardinality constraint.
- **Classical SA Fallback** — Simulated Annealing solves the same QUBO formulation; fully interchangeable with QAOA for comparison or environments without Qiskit.
- **Markowitz Optimization** — Mean-variance efficient frontier; maximizes Sharpe ratio or targets a specific return; supports min-variance variant.
- **Out-of-Sample Backtesting** — Portfolio simulated from 2021 onward with monthly rebalancing and drift-based triggers.
- **Risk Monitoring** — Continuous computation of Sharpe ratio, max drawdown, Value-at-Risk (VaR), and annualized volatility; configurable breach alerts.
- **QAOA vs SA Comparison** — Side-by-side view of quantum and classical pipelines with metric differentials.
- **Modern Web Interface** — Next.js 16 + React 19 frontend with live market ticker, interactive charts (Recharts), and dark-mode-ready Tailwind CSS design.

---

## Technology Stack

### Backend (AI/ML Engine)

| Library | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Runtime |
| PyTorch | 2.x | LSTM, DQN neural networks |
| Qiskit | 1.x | QAOA quantum circuit simulation |
| qiskit-optimization | latest | QUBO formulation & converters |
| qiskit-algorithms | latest | QAOA algorithm |
| hmmlearn | 0.3+ | Hidden Markov Model (regime) |
| scikit-learn | 1.x | Preprocessing, MinMaxScaler |
| NumPy / Pandas | latest | Numerical computation, DataFrames |
| SciPy | latest | Optimization (minimize for Markowitz) |
| yfinance | latest | Yahoo Finance market data |
| FastAPI | 0.100+ | REST API server |
| Uvicorn | latest | ASGI server |
| Joblib | latest | Model serialization |

### Frontend

| Library | Version | Purpose |
|---|---|---|
| Next.js | 16 | React framework (App Router) |
| React | 19 | UI library |
| TypeScript | 5.x | Type safety |
| Recharts | 2.x | Line, Pie, Area charts |
| Tailwind CSS | 4 | Utility-first styling |

---

## Project Structure

```
MINOR2/
├── AI_CORE/                            # Python backend
│   ├── app/
│   │   ├── config.py                   # Asset universe, date ranges, model hyperparams
│   │   ├── main.py                     # FastAPI server (endpoints)
│   │   ├── run_pipeline.py             # 5-stage QAOA pipeline orchestrator
│   │   └── run_pipeline_classical.py   # Classical SA pipeline (alternative)
│   │
│   ├── models/
│   │   ├── lstm_model.py               # LSTM architecture + train/predict helpers
│   │   ├── dqn_agent.py                # Double DQN agent (128 hidden, 24 actions)
│   │   ├── portfolio_optimizer.py      # Markowitz mean-variance optimizer
│   │   ├── regime_model.py             # HMM market regime detector
│   │   ├── qaoa_optimizer.py           # QAOA asset selection via Qiskit
│   │   └── sa_optimizer.py             # Simulated annealing optimizer (QUBO)
│   │
│   ├── services/
│   │   ├── data_services.py            # Yahoo Finance fetch + CSV cache
│   │   ├── feature_engineering.py      # MA, RSI, MACD, Momentum, Volatility
│   │   ├── regime_detection.py         # HMM regime labeling + transitions
│   │   ├── trading_agent.py            # Live inference wrapper (LSTM + DQN)
│   │   ├── risk_manager.py             # Sharpe, VaR, drawdown, breach checks
│   │   ├── portfolio_backtest.py       # Simulate portfolio; cumulative returns
│   │   ├── rebalancer.py               # Drift detection; regime-aware rebalancing
│   │   └── investor_profile.py         # Maps user inputs → risk score + type
│   │
│   ├── data/
│   │   └── raw/                        # CSV cache of downloaded price data
│   │       └── {TICKER}_train.csv
│   │
│   ├── models/saved/                   # Trained model weights (auto-created)
│   │   ├── lstm_{TICKER}.pt            # Per-stock LSTM weights
│   │   ├── hmm_model.pkl               # HMM pickle
│   │   └── dqn_weights.pth             # DQN state dict
│   │
│   ├── train_lstm.py                   # Train all per-stock LSTM models
│   ├── train_dqn.py                    # Train DQN via simulated episodes
│   ├── train_hmm.py                    # Train HMM on Nifty 50 history
│   └── requirements.txt                # Python dependencies
│
├── Frontend/                           # Next.js frontend
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx                # Home: mandate configuration
│   │   │   ├── results/page.tsx        # Portfolio results & charts
│   │   │   ├── analysis/page.tsx       # Deep dive: per-asset signals & metrics
│   │   │   ├── compare/page.tsx        # QAOA vs Classical SA comparison
│   │   │   ├── layout.tsx              # Root layout + global providers
│   │   │   └── api/market/route.ts     # Server route: live ticker data
│   │   │
│   │   ├── components/
│   │   │   ├── TickerTape.tsx          # Scrolling live market indices
│   │   │   ├── TopBar.tsx              # Navigation header
│   │   │   ├── AllocationChart.tsx     # Pie chart: asset weights
│   │   │   ├── PortfolioValueChart.tsx # Line chart: portfolio equity curve
│   │   │   ├── RiskMetrics.tsx         # Card grid: Sharpe, drawdown, VaR
│   │   │   ├── RegimeInfo.tsx          # Current regime + history strip
│   │   │   └── LoadingSpinner.tsx      # Loading state overlay
│   │   │
│   │   └── lib/
│   │       ├── types.ts                # TypeScript interfaces (request/response)
│   │       ├── api.ts                  # API client functions
│   │       └── mockData.ts             # Fallback data for offline dev
│   │
│   ├── package.json
│   └── tsconfig.json
│
└── README.md
```

---

## Prerequisites

- **Python** 3.10 or higher
- **Node.js** 18 or higher (with npm)
- **Git**
- A stable internet connection (for yfinance data fetching on first run)

> **Note on Qiskit:** QAOA simulation requires `qiskit`, `qiskit-optimization`, and `qiskit-algorithms`. These install via `requirements.txt`. For large asset universes (>10 assets), the system automatically pre-filters candidates and falls back to a classical brute-force or greedy solver.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd MINOR2
```

### 2. Backend Setup (Python / FastAPI)

```bash
cd AI_CORE

# Create and activate a virtual environment
python -m venv myenv

# Windows
myenv\Scripts\activate

# macOS / Linux
source myenv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### 3. Frontend Setup (Next.js)

```bash
cd ../Frontend
npm install
```

---

## Training Models

Trained model weights are stored in `AI_CORE/models/saved/`. If this directory is empty or missing, train the models before running the pipeline. Training order matters: **HMM first, then LSTM, then DQN**.

```bash
cd AI_CORE

# Activate virtual environment first (see above)

# 1. Train HMM regime detector on Nifty 50 history
python train_hmm.py

# 2. Train per-stock LSTM models (one model per ticker)
python train_lstm.py
# To retrain all tickers even if weights exist:
python train_lstm.py --force

# 3. Train DQN strategy agent (runs 500 simulated episodes)
python train_dqn.py
```

| Script | Output | Duration (approx) |
|---|---|---|
| `train_hmm.py` | `models/saved/hmm_model.pkl` | ~1 min |
| `train_lstm.py` | `models/saved/lstm_{TICKER}.pt` (×15) | ~5–15 min |
| `train_dqn.py` | `models/saved/dqn_weights.pth` | ~10–20 min |

> Training data (2005–2020) is fetched from Yahoo Finance and cached as CSV files in `data/raw/` for subsequent runs.

---

## Running the Application

Open **two terminal windows** from the project root.

### Terminal 1 — Start the Backend API

```bash
cd AI_CORE
# Activate venv if not already active
myenv\Scripts\activate   # Windows
# or: source myenv/bin/activate

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The FastAPI server starts at `http://localhost:8000`. Interactive API docs are available at `http://localhost:8000/docs`.

### Terminal 2 — Start the Frontend

```bash
cd Frontend
npm run dev
```

The Next.js dev server starts at `http://localhost:3000`.

Open `http://localhost:3000` in your browser.

---

## Usage Walkthrough

### Step 1 — Configure Your Investment Mandate (`/`)

On the home page, enter:
- **Principal Capital** — amount to invest (₹100,000 to ₹10,000,000+)
- **Risk Tolerance** — Conservative, Moderate, or Aggressive
- **Investment Horizon** — 1 to 5 years
- **Excluded Assets** *(optional)* — tickers to exclude from consideration

Click **"Optimize Portfolio"** to run the full 5-stage pipeline.

### Step 2 — View Results (`/results`)

Once optimization completes, the results page shows:
- **Asset Allocation** — pie chart of final portfolio weights
- **Portfolio Equity Curve** — simulated portfolio growth from 2021 onward
- **Risk Metrics** — Sharpe ratio, maximum drawdown, VaR (95%), annualized volatility
- **Market Regime** — current detected regime (Bull / Bear / Sideways) and regime history strip
- **Selected Assets** — table of picked stocks with weights, predicted returns, and sector

### Step 3 — Deep Analysis (`/analysis`)

Navigate to `/analysis` for:
- Per-asset LSTM signal values and feature breakdowns
- Regime distribution chart (% of time in each state)
- Efficient frontier scatter plot
- Historical metric timeline

### Step 4 — Compare Pipelines (`/compare`)

Navigate to `/compare` to run both pipelines (QAOA and SA) and see:
- Side-by-side selected assets and weights
- Metric differentials (Sharpe, drawdown, final value)
- Pipeline execution time comparison

---

## API Reference

The FastAPI backend exposes the following endpoints. Full interactive documentation is available at `http://localhost:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check; returns `{"status": "ok"}` |
| `POST` | `/investor-profile` | Compute risk score and investor type from mandate |
| `POST` | `/fetch-data` | Fetch and cache market data for given tickers |
| `POST` | `/optimize` | Run full 5-stage QAOA pipeline; returns portfolio JSON |
| `POST` | `/optimize-classical` | Run SA (classical) pipeline |
| `GET` | `/api/market` | Live market quotes for ticker tape (via Next.js route) |

### Example Request — `/optimize`

```json
POST /optimize
{
  "capital": 1000000,
  "risk_tolerance": "moderate",
  "horizon_years": 3,
  "excluded_tickers": []
}
```

### Example Response

```json
{
  "portfolio_weights": {"RELIANCE.NS": 0.22, "INFY.NS": 0.18, ...},
  "selected_assets": ["RELIANCE.NS", "INFY.NS", "HDFCBANK.NS", ...],
  "backtest": {
    "final_value": 1482300,
    "sharpe_ratio": 1.34,
    "max_drawdown": -8.2,
    "var_95": -2.1,
    "equity_curve": [...]
  },
  "regime": "bull",
  "pipeline": "qaoa"
}
```

---

## Data

| Property | Value |
|---|---|
| **Source** | Yahoo Finance via `yfinance` |
| **Asset Universe** | Up to 262 NSE stocks (Nifty 500); loaded from `nifty500_tickers.json` |
| **Default Fallback (15 tickers)** | See below |
| **Training Range** | 2005-01-01 to 2020-12-31 |
| **Test / Live Range** | 2021-01-01 onward |
| **Cache Location** | `AI_CORE/data/raw/{TICKER}_train.csv` |
| **Rebalancing** | Monthly (with drift-based intra-month triggers) |

### Default 15-Ticker Universe

| Sector | Tickers |
|---|---|
| Growth / Technology | RELIANCE, INFY, WIPRO, LT, BHARTIARTL |
| Banking & Finance | HDFCBANK, ICICIBANK, SBIN, KOTAKBANK, AXISBANK |
| Defensive / Consumer | ITC, HINDUNILVR, SUNPHARMA, TITAN, MARUTI |

> All tickers are suffixed with `.NS` for NSE listings when fetched from Yahoo Finance.

---

## Model Details

### LSTM — Return Forecasting

| Parameter | Value |
|---|---|
| Input sequence length | 20 trading days |
| Hidden size | 64 units |
| LSTM layers | 2 |
| Input features | Return, MA_10, MA_50, Volatility_20, RSI_14, MACD, Momentum, Regime |
| Output | Scalar next-day predicted return |
| Training epochs | 30 per ticker |
| One model per | Individual stock ticker |
| Saved to | `models/saved/lstm_{TICKER}.pt` |

### HMM — Regime Detection

| Parameter | Value |
|---|---|
| Model type | Gaussian HMM |
| Number of states | 3 (Bull, Bear, Sideways) |
| Input features | Nifty 50 log returns + 20-day rolling volatility |
| Covariance type | Full |
| Saved to | `models/saved/hmm_model.pkl` |

### DQN — Strategy Selection

| Parameter | Value |
|---|---|
| Architecture | Fully-connected, 128 hidden units |
| Algorithm | Double DQN with experience replay |
| State space | Predicted returns (N assets) + regime (3) + portfolio state |
| Action space | 24 discrete actions (3 risk × 4 cardinality × 2 rebalance) |
| Training episodes | 500 simulated episodes |
| Epsilon decay | 0.995 per episode |
| Saved to | `models/saved/dqn_weights.pth` |

### QAOA — Quantum Asset Selection

| Parameter | Value |
|---|---|
| Problem formulation | QUBO (Quadratic Unconstrained Binary Optimization) |
| Objective | Maximize return, minimize covariance (weighted sum) |
| Constraint | Cardinality (number of assets from DQN) |
| Quantum backend | Qiskit statevector simulator |
| Max qubits | 10 (one qubit per candidate asset) |
| Fallback (>10 assets) | Brute-force (≤20) or greedy heuristic |
| Classical alternative | Simulated Annealing (`sa_optimizer.py`) |

### Markowitz — Weight Allocation

| Parameter | Value |
|---|---|
| Method | Mean-variance optimization (SciPy minimize) |
| Objective | Maximize Sharpe ratio (default), or minimize variance |
| Constraints | Weights sum to 1; all weights ≥ 0 (long-only) |
| Input | Predicted returns + historical covariance matrix |

---

## Configuration

All key parameters are centralized in [AI_CORE/app/config.py](AI_CORE/app/config.py).

```python
# Date ranges
TRAIN_START = "2005-01-01"
TRAIN_END   = "2020-12-31"
TEST_START  = "2021-01-01"

# Model hyperparameters
LSTM_SEQ_LEN  = 20
LSTM_EPOCHS   = 30
LSTM_HIDDEN   = 64
HMM_STATES    = 3
DQN_EPISODES  = 500
QAOA_MAX_QUBITS = 10

# Risk limits (breach triggers alert)
MAX_DRAWDOWN_LIMIT = -0.15   # -15%
VAR_95_LIMIT       = -0.03   # -3%
VOLATILITY_LIMIT   =  0.30   # 30%
```

To extend the asset universe beyond the 15-stock default, provide a `nifty500_tickers.json` file in `AI_CORE/` with a list of NSE ticker symbols (without the `.NS` suffix).

---

## Contributing

1. Fork the repository and create a feature branch: `git checkout -b feature/your-feature-name`
2. Make changes; ensure the backend API still starts and the frontend renders correctly.
3. Commit with a descriptive message and open a pull request against `main`.
4. For model changes, include benchmark numbers (Sharpe, drawdown) comparing old vs. new.

---

## License

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2026 QuantEdge AI Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```
