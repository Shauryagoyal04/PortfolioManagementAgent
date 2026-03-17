import os

# ── Paths ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
MODELS_DIR = os.path.join(BASE_DIR, "models", "saved")

# ── Assets ─────────────────────────────────────────────────────────
DEFAULT_ASSETS = ["AAPL", "MSFT", "GOOGL", "SPY", "TLT", "GLD"]

# ── Model Params ───────────────────────────────────────────────────
LSTM_SEQ_LENGTH = 20
LSTM_EPOCHS = 30
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 2

HMM_N_STATES = 3

RL_EPISODES = 200
RL_GAMMA = 0.95
RL_EPSILON_START = 1.0
RL_EPSILON_MIN = 0.01
RL_EPSILON_DECAY = 0.995

# ── Risk Limits ────────────────────────────────────────────────────
MAX_DRAWDOWN_LIMIT = -0.15
VAR_LIMIT = -0.03
VOLATILITY_LIMIT = 0.30
REBALANCE_DRIFT_THRESHOLD = 0.05

# ── Data Params ────────────────────────────────────────────────────
# Training data: historical period for model training
TRAIN_START = "2005-01-01"
TRAIN_END = "2020-12-31"

# Test/inference data: user-facing period for portfolio results
TEST_START = "2021-01-01"

DATA_PERIOD = "5y"  # kept for backward compatibility
RISK_FREE_RATE = 0.02