import numpy as np
import pandas as pd
from models.regime_model import MarketRegimeDetector, load_hmm_model


def detect_market_regime(df, n_states=3):
    """Train a new HMM on the data and add a labelled regime column to df.

    This looks at the whole series, so it is only for describing history.
    Backtests and live use should load the saved model (load_regime_detector)
    and use its causal regime_series().
    """

    detector = MarketRegimeDetector(n_states=n_states)

    features = detector.train(df)
    regimes = detector.predict_regime(features)

    df = df.loc[features.index].copy()
    df["regime"] = regimes

    return df


def load_regime_detector():
    """The saved NIFTY 50 regime detector, or None if it has not been trained."""
    try:
        return load_hmm_model()
    except (FileNotFoundError, OSError):
        return None


def detect_regime_from_model(hmm_model, returns):
    """Use a pre-trained HMM to predict regime from a return series."""

    data = np.array(returns).reshape(-1, 1)
    regimes = hmm_model.predict(data)

    return regimes
