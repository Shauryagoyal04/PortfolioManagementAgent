import pandas as pd
import yfinance as yf
import os
import time


DATA_DIR = "data/raw"


def fetch_stock_data(ticker="AAPL", period="5y"):
    print(f"Fetching data for {ticker}...")
    
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)

    if df.empty:
        raise ValueError(f"No data fetched for {ticker}. Check ticker symbol.")

    df.reset_index(inplace=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    file_path = os.path.join(DATA_DIR, f"{ticker}.csv")
    df.to_csv(file_path, index=False)

    print(f"Data saved to {file_path}")
    return df


def fetch_multi_asset_data(tickers, period="5y"):

    print("Fetching multi-asset market data...")

    data = {}

    for ticker in tickers:

        print(f"Downloading {ticker}...")

        stock = yf.Ticker(ticker)
        df = stock.history(period=period)

        if df.empty:
            print(f"Warning: No data for {ticker}")
            continue

        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        data[ticker] = df["Close"]

    combined_df = pd.DataFrame(data)
    combined_df = combined_df.ffill().bfill()
    combined_df.dropna(inplace=True)

    os.makedirs(DATA_DIR, exist_ok=True)

    file_path = os.path.join(DATA_DIR, "multi_asset_prices.csv")
    combined_df.to_csv(file_path)

    print(f"Multi-asset data saved to {file_path}")

    return combined_df


def load_multi_asset_data(path=None):
    """Load previously saved multi-asset price data from CSV."""

    if path is None:
        path = os.path.join(DATA_DIR, "multi_asset_prices.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}. Run fetch_multi_asset_data first.")

    df = pd.read_csv(path, index_col=0, parse_dates=True)

    return df


def load_stock_data(ticker="AAPL"):
    """Load previously saved single-stock data from CSV."""

    path = os.path.join(DATA_DIR, f"{ticker}.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}. Run fetch_stock_data first.")

    df = pd.read_csv(path, parse_dates=["Date"])

    return df


# ── Date-range based fetching (for train/test split) ──────────────

def fetch_stock_data_by_date(ticker="AAPL", start="2010-01-01", end="2020-12-31", save_suffix=""):
    """Fetch stock data for a specific date range."""
    print(f"Fetching data for {ticker} from {start} to {end}...")

    stock = yf.Ticker(ticker)
    df = stock.history(start=start, end=end)

    if df.empty:
        raise ValueError(f"No data fetched for {ticker} in range {start} to {end}.")

    df.reset_index(inplace=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    file_path = os.path.join(DATA_DIR, f"{ticker}{save_suffix}.csv")
    df.to_csv(file_path, index=False)

    print(f"Data saved to {file_path}")
    return df


def fetch_regime_proxy_data(start, end=None):
    """Fetch Nifty 50 index (^NSEI) Close prices for regime detection.
    Caches to disk and only re-fetches if the cache is older than 1 day.
    """
    from app.config import REGIME_PROXY
    import datetime

    cache_path = os.path.join(DATA_DIR, "regime_proxy_cache.csv")

    # Use cache if it exists and was written today
    if os.path.exists(cache_path):
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(cache_path))
        if (datetime.datetime.now() - mtime).total_seconds() < 86400:
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df[df.index >= pd.Timestamp(start)]
            if not df.empty:
                return df["Close"]

    end = end or "2026-12-31"
    print(f"Fetching regime proxy {REGIME_PROXY} from {start} to {end}...")
    ticker = yf.Ticker(REGIME_PROXY)
    df = ticker.history(start=start, end=end)
    if df.empty:
        raise ValueError(f"No data for regime proxy {REGIME_PROXY}")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    os.makedirs(DATA_DIR, exist_ok=True)
    df[["Close"]].to_csv(cache_path)

    return df["Close"]


def fetch_multi_asset_data_by_date(tickers, start="2010-01-01", end="2020-12-31", filename="multi_asset_prices.csv"):
    """Fetch multi-asset close prices for a specific date range."""
    print(f"Fetching multi-asset data from {start} to {end} ({len(tickers)} tickers)...")

    data = {}
    for i, ticker in enumerate(tickers):
        print(f"  [{i+1}/{len(tickers)}] Downloading {ticker}...")
        stock = yf.Ticker(ticker)
        df = stock.history(start=start, end=end)

        if df.empty:
            print(f"  Warning: No data for {ticker}, skipping.")
            continue

        # Normalize timezone-aware index to timezone-naive
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        data[ticker] = df["Close"]

        # Rate-limit protection: pause every 50 tickers
        if (i + 1) % 50 == 0:
            print(f"  [Rate limit pause] Sleeping 3s after {i+1} tickers...")
            time.sleep(3)

    combined_df = pd.DataFrame(data)

    # Forward-fill then back-fill to handle different trading calendars
    # (e.g., Indian holidays vs US holidays)
    combined_df = combined_df.ffill().bfill()

    # Drop any rows that are still all-NaN (shouldn't happen after ffill/bfill)
    combined_df.dropna(how="all", inplace=True)

    print(f"Combined shape before any remaining NaN drop: {combined_df.shape}")

    # Drop rows where any column is still NaN (edge case: very start of data)
    combined_df.dropna(inplace=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    file_path = os.path.join(DATA_DIR, filename)
    combined_df.to_csv(file_path)

    print(f"Multi-asset data saved to {file_path} ({combined_df.shape[0]} rows, {combined_df.shape[1]} assets)")
    return combined_df


def fetch_train_data(tickers):
    """Fetch training period data (2010-2020)."""
    from app.config import TRAIN_START, TRAIN_END
    return fetch_multi_asset_data_by_date(
        tickers, start=TRAIN_START, end=TRAIN_END,
        filename="multi_asset_train.csv"
    )


def fetch_test_data(tickers, end=None):
    """Fetch test/inference period data (2021 onwards)."""
    from app.config import TEST_START
    return fetch_multi_asset_data_by_date(
        tickers, start=TEST_START, end=end or "2026-03-16",
        filename="multi_asset_test.csv"
    )


def load_train_data():
    """Load training period price data."""
    path = os.path.join(DATA_DIR, "multi_asset_train.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Training data not found: {path}")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    # Remove timezone if present
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


def load_test_data():
    """Load test period price data."""
    path = os.path.join(DATA_DIR, "multi_asset_test.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Test data not found: {path}")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df