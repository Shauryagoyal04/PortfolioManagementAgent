import numpy as np
import pandas as pd
import joblib
import os
from hmmlearn.hmm import GaussianHMM

MODEL_PATH = "models/saved/hmm_model.pkl"


class MarketRegimeDetector:

    def __init__(self, n_states=3):
        self.n_states = n_states
        self.model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=100)

    def prepare_features(self, df):

        returns = df["Close"].pct_change().dropna()
        volatility = returns.rolling(10).std().dropna()

        data = pd.concat([returns, volatility], axis=1).dropna()
        data.columns = ["returns", "volatility"]

        # Normalize to prevent overflow in HMM matmul operations
        from sklearn.preprocessing import StandardScaler
        self._scaler = StandardScaler()
        data_scaled = pd.DataFrame(
            self._scaler.fit_transform(data),
            index=data.index,
            columns=data.columns,
        )

        return data_scaled

    def train(self, df):

        features = self.prepare_features(df)
        self.model.fit(features)

        return features

    def predict_regime(self, features):

        regimes = self.model.predict(features)

        return regimes


def train_hmm(returns, n_states=3):
    """Train HMM on return series. Returns (model, states)."""

    data = returns.reshape(-1, 1)

    model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=1000)
    model.fit(data)

    states = model.predict(data)

    return model, states


def save_hmm_model(model, path=MODEL_PATH):

    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"HMM model saved to {path}")


def load_hmm_model(path=MODEL_PATH):

    model = joblib.load(path)
    return model