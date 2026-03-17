import pandas as pd
import numpy as np

def add_features(df):
    df = df.copy()

    # Daily Return
    df['Return'] = df['Close'].pct_change()

    # Moving Averages
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()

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

    # Target variable (next-day return)
    df['Target'] = df['Return'].shift(-1)

    df.dropna(inplace=True)

    return df