import os
import warnings

import numpy as np
import pandas as pd
import joblib
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler

from app.config import MODELS_DIR

MODEL_PATH = os.path.join(MODELS_DIR, "hmm_model.pkl")

# Regime labels used everywhere else in the code base.
BULL, BEAR, SIDEWAYS = 0, 1, 2
REGIME_LABELS = {BULL: "Bull", BEAR: "Bear", SIDEWAYS: "Sideways"}


class MarketRegimeDetector:
    """Gaussian HMM on (daily return, 10-day volatility) of one price series.

    An HMM numbers its hidden states in no fixed order, so after training the
    states are mapped to labels by their mean return: highest = Bull,
    lowest = Bear, the rest = Sideways. The feature scaler is fitted once, at
    training time, and saved with the model.
    """

    FORMAT_VERSION = 2

    def __init__(self, n_states=3, random_state=42):
        self.n_states = n_states
        self.model = GaussianHMM(n_components=n_states, covariance_type="diag",
                                 n_iter=100, random_state=random_state)
        self._scaler = None
        self.state_to_label = None
        self.format_version = self.FORMAT_VERSION

    # ── features ──────────────────────────────────────────────────
    @staticmethod
    def raw_features(df):
        returns = df["Close"].pct_change()
        volatility = returns.rolling(10).std()
        data = pd.concat([returns, volatility], axis=1).dropna()
        data.columns = ["returns", "volatility"]
        return data

    def prepare_features(self, df, fit=False):
        data = self.raw_features(df)
        scaler = self._scaler
        if fit:
            scaler = self._scaler = StandardScaler().fit(data)
        elif scaler is None:
            warnings.warn("HMM has no saved scaler (old model file); scaling on this data only. "
                          "Retrain it with `python train_hmm.py`.")
            scaler = StandardScaler().fit(data)
        return pd.DataFrame(scaler.transform(data), index=data.index, columns=data.columns)

    # ── training ──────────────────────────────────────────────────
    def train(self, df):
        features = self.prepare_features(df, fit=True)
        self.model.fit(features)
        self._set_labels()
        return features

    def _set_labels(self):
        order = np.argsort(self.model.means_[:, 0])  # ascending mean return
        mapping = np.full(self.model.n_components, SIDEWAYS, dtype=int)
        mapping[order[-1]] = BULL
        mapping[order[0]] = BEAR
        self.state_to_label = mapping

    # ── inference ─────────────────────────────────────────────────
    def predict_regime(self, features):
        """Viterbi labels. The path uses later days to label earlier ones, so use
        this for describing history, never inside a backtest."""
        return self.state_to_label[self.model.predict(features)]

    def filter_regime(self, features):
        """Causal labels: the label for day t uses only days up to t (forward filter)."""
        X = np.asarray(features, dtype=float)
        m = self.model
        n = m.n_components
        loglik = np.column_stack([
            multivariate_normal.logpdf(X, mean=m.means_[k], cov=m.covars_[k], allow_singular=True)
            for k in range(n)
        ])
        log_trans = np.log(m.transmat_ + 1e-300)
        log_alpha = np.log(m.startprob_ + 1e-300) + loglik[0]
        out = np.empty(len(X), dtype=int)
        out[0] = np.argmax(log_alpha)
        for t in range(1, len(X)):
            log_alpha = logsumexp(log_alpha[:, None] + log_trans, axis=0) + loglik[t]
            log_alpha -= logsumexp(log_alpha)
            out[t] = np.argmax(log_alpha)
        return self.state_to_label[out]

    def regime_series(self, close: pd.Series) -> pd.Series:
        """Causal regime label for each date of a close-price series."""
        features = self.prepare_features(pd.DataFrame({"Close": close}))
        return pd.Series(self.filter_regime(features), index=features.index, name="regime")

    def labelled_transmat(self):
        """Transition matrix with rows/columns in label order (Bull, Bear, Sideways)."""
        T = np.zeros((3, 3))
        lab = self.state_to_label
        for i in range(self.model.n_components):
            for j in range(self.model.n_components):
                T[lab[i], lab[j]] += self.model.transmat_[i, j]
        rows = T.sum(axis=1, keepdims=True)
        rows[rows == 0] = 1
        return T / rows


def train_hmm(returns, n_states=3):
    """Train HMM on return series. Returns (model, states)."""

    data = returns.reshape(-1, 1)

    model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=1000, random_state=42)
    model.fit(data)

    states = model.predict(data)

    return model, states


def save_hmm_model(detector, path=MODEL_PATH):
    """Save the whole detector: HMM, feature scaler and state labels."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(detector, path)
    print(f"HMM model saved to {path}")


def load_hmm_model(path=MODEL_PATH):
    """Load a MarketRegimeDetector. Files from before format 2 held only the
    GaussianHMM; they are wrapped, with a warning, because their scaler is lost."""
    obj = joblib.load(path)
    if isinstance(obj, MarketRegimeDetector):
        return obj
    warnings.warn("Old HMM file without its scaler; retrain with `python train_hmm.py`.")
    det = MarketRegimeDetector(n_states=obj.n_components)
    det.model = obj
    det._set_labels()
    det.format_version = 1
    return det
