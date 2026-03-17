import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from models.regime_model import MarketRegimeDetector, train_hmm, save_hmm_model
from services.data_services import fetch_stock_data, load_stock_data, fetch_stock_data_by_date


def train():
    from app.config import TRAIN_START, TRAIN_END

    # Try loading cached training data, otherwise fetch 2000-2020
    try:
        df = load_stock_data("RELIANCE.NS_train")
    except FileNotFoundError:
        df = fetch_stock_data_by_date("RELIANCE.NS", start=TRAIN_START, end=TRAIN_END, save_suffix="_train")

    print("Training HMM with MarketRegimeDetector...")

    detector = MarketRegimeDetector(n_states=3)
    features = detector.train(df)
    regimes = detector.predict_regime(features)

    save_hmm_model(detector.model)

    print(f"\nRegime distribution: {dict(zip(*__import__('numpy').unique(regimes, return_counts=True)))}")
    print("First 20 Market States:")
    print(regimes[:20])


if __name__ == "__main__":
    train()