import numpy as np
import pandas as pd
from models.regime_model import MarketRegimeDetector, load_hmm_model


def detect_market_regime(df, n_states=3):
    """Train a new HMM on the data and add regime column to df."""

    detector = MarketRegimeDetector(n_states=n_states)

    features = detector.train(df)

    regimes = detector.predict_regime(features)

    df = df.loc[features.index].copy()
    df["regime"] = regimes

    return df


def detect_regime_from_model(hmm_model, returns):
    """Use a pre-trained HMM to predict regime from a return series."""

    data = np.array(returns).reshape(-1, 1)
    regimes = hmm_model.predict(data)

    return regimes