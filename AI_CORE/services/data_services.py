import pandas as pd
import yfinance as yf
import os
import time
import datetime

from app.config import DATA_DIR

FFILL_LIMIT = 5             # trading days a missing price may be carried (holidays, halts)
REFRESH_AFTER_HOURS = 12    # cached test prices older than this are topped up


def fetch_end_date():
    """yfinance's end date is exclusive: tomorrow includes today's close."""
    return (datetime.date.today() + datetime.timedelta(days=1)).isoformat()


def clean_price_frame(df):
    """Align close prices of many stocks without inventing any.

    Gaps of up to FFILL_LIMIT days are carried forward. Before a stock's
    first trade (listed later) and after it stops trading the price stays
    missing; the old back-fill gave such stocks a flat, riskless-looking
    history that the optimisers liked.
    """
    df = df.sort_index()
    df = df.ffill(limit=FFILL_LIMIT)
    return df.dropna(how="all")


def _undo_backfill(df, min_run=5):
    """Caches written by older versions back-filled late listings with their
    first price. Blank such leading flat runs again (all but the last day)."""
    df = df.copy()
    for col in df.columns:
        s = df[col]
        first = s.first_valid_index()
        if first is None:
            continue
        vals = s.loc[first:].values
        run = 1
        while run < len(vals) and vals[run] == vals[0]:
            run += 1
        if run > min_run:
            pos = df.index.get_loc(first)
            df.iloc[pos:pos + run - 1, df.columns.get_loc(col)] = float("nan")
    return df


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

    combined_df = clean_price_frame(pd.DataFrame(data))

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


def to_date_index(df):
    """Index a single-ticker frame (with a 'Date' column or index) by plain
    calendar date, timezone dropped, so different tickers line up day by day."""
    df = df.copy()
    dates = df["Date"] if "Date" in df.columns else df.index.to_series()
    dates = pd.to_datetime(dates, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    df.index = pd.DatetimeIndex(dates.values, name="Date")
    if "Date" in df.columns:
        df = df.drop(columns="Date")
    return df[~df.index.duplicated(keep="last")].sort_index()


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

    end = end or fetch_end_date()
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

    # Carry short gaps only; stocks listed later stay empty until they trade
    combined_df = clean_price_frame(pd.DataFrame(data))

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
    """Fetch test/inference period data (2021 up to today)."""
    from app.config import TEST_START
    return fetch_multi_asset_data_by_date(
        tickers, start=TEST_START, end=end or fetch_end_date(),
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
    return _undo_backfill(df)


def load_test_data():
    """Load test period price data."""
    path = os.path.join(DATA_DIR, "multi_asset_test.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Test data not found: {path}")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return _undo_backfill(df)

def _download_closes(tickers, start, end):
    """Close prices for many tickers in one request."""
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True,
                      progress=False, threads=True, group_by="column")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(raw.columns, pd.MultiIndex):
        close.columns = list(tickers)[:1]
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    return close.dropna(how="all")


def refresh_test_data(tickers, overlap_days=10):
    """Top up the cached test prices with the days since the cache was written.

    Prices are dividend-adjusted, so a dividend paid since the last download
    shifts all older prices. The new download overlaps the cache by a few days;
    each stock's older history is rescaled so the two pieces join smoothly.
    """
    old = load_test_data()
    since = (old.index[-1] - pd.Timedelta(days=overlap_days)).date().isoformat()
    print(f"Updating test prices from {since}...")
    new = _download_closes(tickers, since, fetch_end_date())
    if new.empty:
        return old
    cols = [c for c in old.columns.union(new.columns) if c in set(tickers) | set(old.columns)]
    old = old.reindex(columns=cols)
    new = new.reindex(columns=cols)
    for col in cols:
        both = old[col].dropna().index.intersection(new[col].dropna().index)
        if len(both):
            day = both[-1]
            old[col] *= new.at[day, col] / old.at[day, col]
    merged = pd.concat([old[old.index < new.index[0]], new])
    merged = clean_price_frame(merged[~merged.index.duplicated(keep="last")])
    merged.to_csv(os.path.join(DATA_DIR, "multi_asset_test.csv"))
    print(f"Test prices now end {merged.index[-1].date()}")
    return merged


def get_test_data(tickers, min_coverage=0.5):
    """Test-period prices for the given tickers: the cache, topped up once it
    is older than REFRESH_AFTER_HOURS, or a full download if missing/too small."""
    path = os.path.join(DATA_DIR, "multi_asset_test.csv")
    try:
        df = load_test_data()
    except FileNotFoundError:
        return fetch_test_data(tickers)
    if sum(t in df.columns for t in tickers) < len(tickers) * min_coverage:
        print(f"Cached test data only has {len(df.columns)} stocks. Re-fetching...")
        return fetch_test_data(tickers)
    age_hours = (time.time() - os.path.getmtime(path)) / 3600
    if age_hours > REFRESH_AFTER_HOURS:
        try:
            df = refresh_test_data(tickers)
        except Exception as e:
            print(f"Warning: could not update test prices ({e}); using cache ending {df.index[-1].date()}")
    return df[[c for c in df.columns if c in tickers]]
