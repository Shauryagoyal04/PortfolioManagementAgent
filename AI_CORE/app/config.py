import os
import json

# ── Paths ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
MODELS_DIR = os.path.join(BASE_DIR, "models", "saved")

# ── Regime proxy: Nifty 50 index ──────────────────────────────────
REGIME_PROXY = "^NSEI"

# ── Assets (Nifty 500) ────────────────────────────────────────────
_tickers_path = os.path.join(BASE_DIR, "data", "nifty500_tickers.json")
try:
    with open(_tickers_path) as _f:
        DEFAULT_ASSETS = json.load(_f)
except FileNotFoundError:
    # Fallback to original 15 stocks if JSON not found
    DEFAULT_ASSETS = [
        "RELIANCE.NS", "INFY.NS", "WIPRO.NS", "LT.NS", "BHARTIARTL.NS",
        "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS", "AXISBANK.NS",
        "ITC.NS", "HINDUNILVR.NS", "SUNPHARMA.NS", "TITAN.NS", "MARUTI.NS",
    ]

# ── Model Params ───────────────────────────────────────────────────
LSTM_SEQ_LENGTH = 20
LSTM_EPOCHS = 100          # upper limit; training stops early when validation stops improving
LSTM_PATIENCE = 10         # epochs without validation improvement before stopping
LSTM_BATCH_SIZE = 64
LSTM_LEARNING_RATE = 1e-3
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 2

HMM_N_STATES = 3

# ── Risk Limits ────────────────────────────────────────────────────
MAX_DRAWDOWN_LIMIT = -0.15
VAR_LIMIT = -0.03
VOLATILITY_LIMIT = 0.30
REBALANCE_DRIFT_THRESHOLD = 0.05

# ── Data Params ────────────────────────────────────────────────────
TRAIN_START = "2005-01-01"
TRAIN_END = "2020-12-31"
TEST_START = "2021-01-01"

RISK_FREE_RATE = 0.07  # India risk-free rate (~7% govt bond)
