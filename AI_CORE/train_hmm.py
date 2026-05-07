"""
Train HMM regime detector.
Uses Nifty 50 index (^NSEI) as the market proxy for regime detection.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
from models.regime_model import MarketRegimeDetector, save_hmm_model
from services.data_services import load_stock_data, fetch_stock_data_by_date


def train():
    from app.config import TRAIN_START, TRAIN_END, REGIME_PROXY

    # Sanitize ticker for use as a filename (remove ^ prefix)
    safe_name = REGIME_PROXY.replace("^", "") + "_train"

    # Try loading cached training data (saved as NSEI_train.csv), otherwise fetch
    try:
        df = load_stock_data(safe_name)
    except FileNotFoundError:
        df = fetch_stock_data_by_date(REGIME_PROXY, start=TRAIN_START, end=TRAIN_END, save_suffix="_train")
        # Also save under the sanitized filename for future cache hits
        import os
        from app.config import DATA_DIR
        df.to_csv(os.path.join(DATA_DIR, f"{safe_name}.csv"), index=False)

    print("Training HMM with MarketRegimeDetector...")

    detector = MarketRegimeDetector(n_states=3)
    features = detector.train(df)
    regimes = detector.predict_regime(features)

    save_hmm_model(detector.model)

    unique, counts = np.unique(regimes, return_counts=True)
    print(f"\nRegime distribution: {dict(zip(unique.tolist(), counts.tolist()))}")
    print("First 20 Market States:")
    print(regimes[:20])


if __name__ == "__main__":
    train()
