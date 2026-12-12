import pandas as pd
import numpy as np

# Inputs the LSTM sees for each day. Price levels (MA_10, MA_50 in rupees) drift over
# the years, so the model gets the distance of the close from each average instead.
FEATURE_COLUMNS = ['Return', 'MA_10_ratio', 'MA_50_ratio', 'Volatility', 'RSI', 'regime']


def add_features(df):
    """Add technical features and the next-day Target.

    Rows are dropped only when a *feature* is missing (the warm-up of the rolling
    windows). The newest row keeps a NaN Target, because tomorrow's return is not
    known yet: that row is exactly the one live prediction needs. Training code
    must drop rows with a NaN Target itself.
    """
    df = df.copy()

    # Daily Return
    df['Return'] = df['Close'].pct_change()

    # Moving Averages
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    df['MA_10_ratio'] = df['Close'] / df['MA_10'] - 1
    df['MA_50_ratio'] = df['Close'] / df['MA_50'] - 1

    # Volatility
    df['Volatility'] = df['Return'].rolling(window=10).std()

    # RSI
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()

    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Momentum
    df['Momentum'] = df['Close'].pct_change(periods=10)

    # Target variable (next-day return); NaN on the newest row
    df['Target'] = df['Return'].shift(-1)

    df = df.replace([np.inf, -np.inf], np.nan)
    computed = ['Close', 'Return', 'MA_10', 'MA_50', 'MA_10_ratio', 'MA_50_ratio',
                'Volatility', 'RSI', 'MACD', 'MACD_Signal', 'Momentum']
    df = df.dropna(subset=computed)

    return df


def build_stock_features(close: pd.Series, regime: pd.Series) -> pd.DataFrame:
    """Features for one stock, with the market regime (from the NIFTY 50 HMM) of
    the same date. Used the same way in training and in prediction."""
    df = add_features(pd.DataFrame({'Close': close.astype(float)}))
    df['regime'] = regime.reindex(df.index).ffill()
    return df.dropna(subset=['regime'])
