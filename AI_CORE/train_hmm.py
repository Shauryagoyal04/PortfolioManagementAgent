"""
Train HMM regime detector.
Uses Nifty 50 index (^NSEI) as the market proxy for regime detection.
Saves the detector with its feature scaler and its Bull/Bear/Sideways labels.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from models.regime_model import MarketRegimeDetector, save_hmm_model, REGIME_LABELS
from services.data_services import load_stock_data, fetch_stock_data_by_date, to_date_index


def load_proxy_train_data():
    """NIFTY 50 daily data for the training period, indexed by date."""
    from app.config import TRAIN_START, TRAIN_END, REGIME_PROXY, DATA_DIR

    # Sanitize ticker for use as a filename (remove ^ prefix)
    safe_name = REGIME_PROXY.replace("^", "") + "_train"

    # Try loading cached training data (saved as NSEI_train.csv), otherwise fetch
    try:
        df = load_stock_data(safe_name)
    except FileNotFoundError:
        df = fetch_stock_data_by_date(REGIME_PROXY, start=TRAIN_START, end=TRAIN_END, save_suffix="_train")
        # Also save under the sanitized filename for future cache hits
        df.to_csv(os.path.join(DATA_DIR, f"{safe_name}.csv"), index=False)
    return to_date_index(df)


def train():
    df = load_proxy_train_data()

    print("Training HMM with MarketRegimeDetector...")

    detector = MarketRegimeDetector(n_states=3)
    features = detector.train(df)
    regimes = detector.filter_regime(features)

    save_hmm_model(detector)

    for state, label in enumerate(detector.state_to_label):
        print(f"  state {state}: mean scaled return {detector.model.means_[state, 0]:+.3f} -> {REGIME_LABELS[label]}")
    unique, counts = np.unique(regimes, return_counts=True)
    print(f"\nRegime distribution: { {REGIME_LABELS[int(u)]: int(c) for u, c in zip(unique, counts)} }")

    return detector


if __name__ == "__main__":
    train()
