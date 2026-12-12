"""
Train LSTM models for all stocks in the asset universe.
Each stock gets its own model saved as lstm_{TICKER}.pt, together with its
input scaler and metadata. Dynamically picks up whatever tickers are in DEFAULT_ASSETS.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

from app.config import LSTM_SEQ_LENGTH, LSTM_EPOCHS, LSTM_PATIENCE, LSTM_BATCH_SIZE, LSTM_LEARNING_RATE
from models.lstm_model import LSTMModel, save_lstm_model, has_trained_model, has_current_model
from services.feature_engineering import build_stock_features, FEATURE_COLUMNS
from services.regime_detection import load_regime_detector
from services.data_services import load_stock_data, fetch_stock_data_by_date, to_date_index

SEQ_LENGTH = LSTM_SEQ_LENGTH
TEST_SIZE = 0.2   # last 20% of windows: held out, reported only
VAL_SIZE = 0.1    # the 10% before that: picks the epoch to keep (early stopping)
EPOCHS = LSTM_EPOCHS
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_TRAINING_REGIME = None


def training_regime_series():
    """Causal NIFTY 50 regime label for each day of the training period, from the
    saved HMM (trained first if missing or saved in the old format). Cached."""
    global _TRAINING_REGIME
    if _TRAINING_REGIME is None:
        from train_hmm import train as train_hmm, load_proxy_train_data
        detector = load_regime_detector()
        if detector is None or getattr(detector, "format_version", 1) < 2:
            print("No current HMM model; training it first...")
            detector = train_hmm()
        proxy = load_proxy_train_data()
        _TRAINING_REGIME = detector.regime_series(proxy["Close"])
    return _TRAINING_REGIME


def create_sequences(features, targets, seq_length):
    """Window i covers rows i .. i+seq_length-1. Its label is targets[last row],
    which is the return of the day after the window ends."""
    X, y = [], []
    for i in range(len(features) - seq_length + 1):
        X.append(features[i:i + seq_length])
        y.append(targets[i + seq_length - 1])
    return np.array(X), np.array(y)


def _predict(model, X, batch_size=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(model(X[i:i + batch_size].to(DEVICE)).squeeze(-1).cpu())
    return torch.cat(out)


def fit_model(model, X_train, y_train, X_val, y_val, epochs=EPOCHS, patience=LSTM_PATIENCE,
              batch_size=LSTM_BATCH_SIZE, lr=LSTM_LEARNING_RATE, seed=42, verbose=True):
    """Mini-batch training with shuffling and early stopping on the validation
    loss. The weights from the best validation epoch are kept."""
    model.to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_state, best_epoch, waited = float("inf"), None, 0, 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(X_train), generator=gen)
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            xb, yb = X_train[idx].to(DEVICE), y_train[idx].to(DEVICE)
            loss = criterion(model(xb).squeeze(-1), yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)

        val_loss = criterion(_predict(model, X_val), y_val).item()
        if val_loss < best_loss - 1e-10:
            best_loss, best_epoch, waited = val_loss, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  train {total/len(order):.6f}  val {val_loss:.6f}")
        if waited >= patience:
            break

    model.load_state_dict(best_state)
    model.to("cpu")
    return {"best_epoch": best_epoch, "epochs_run": epoch + 1, "val_mse": best_loss}


def evaluate_model(model, X_test, y_test):
    predictions = _predict(model, X_test).numpy()
    actuals = y_test.numpy()

    mse = mean_squared_error(actuals, predictions)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(actuals, predictions)

    predicted_direction = np.sign(predictions)
    actual_direction = np.sign(actuals)
    directional_accuracy = np.mean(predicted_direction == actual_direction)
    baseline_mse = float(np.mean(actuals ** 2))  # always predicting a 0% return

    print(f"  Test MSE: {mse:.6f} (predict-zero: {baseline_mse:.6f}) | RMSE: {rmse:.6f} | "
          f"MAE: {mae:.6f} | DirAcc: {directional_accuracy*100:.1f}%")

    return {"mse": float(mse), "baseline_mse": baseline_mse, "mae": float(mae),
            "directional_accuracy": float(directional_accuracy),
            "beats_baseline": bool(mse < baseline_mse)}


def train_single_stock(ticker: str, force_retrain: bool = False, regime: pd.Series = None):
    """Train an LSTM model for a single stock. Returns True on success."""
    from app.config import TRAIN_START, TRAIN_END

    if not force_retrain and has_current_model(ticker):
        print(f"[SKIP] {ticker} — model already exists. Use force_retrain=True to retrain.")
        return True
    if has_trained_model(ticker) and not force_retrain:
        print(f"[RETRAIN] {ticker} — saved model is in the old format.")

    print(f"\n{'='*60}")
    print(f"Training LSTM for {ticker}")
    print(f"{'='*60}")

    # Load or fetch training data
    safe_name = f"{ticker}_train"
    try:
        df = load_stock_data(safe_name)
    except FileNotFoundError:
        try:
            df = fetch_stock_data_by_date(ticker, start=TRAIN_START, end=TRAIN_END, save_suffix="_train")
        except Exception as e:
            print(f"[FAIL] {ticker} — could not fetch data: {e}")
            return False

    if len(df) < 200:
        print(f"[FAIL] {ticker} — insufficient data ({len(df)} rows, need 200+)")
        return False

    # Features + the NIFTY regime of the same day (same recipe as prediction)
    df = to_date_index(df)
    if regime is None:
        regime = training_regime_series()
    df = build_stock_features(df["Close"], regime)
    df = df.dropna(subset=["Target"])  # the newest day has no label yet

    features = df[FEATURE_COLUMNS].values.astype(np.float64)
    targets = df['Target'].values

    n_seq = len(features) - SEQ_LENGTH + 1
    if n_seq < 50:
        print(f"[FAIL] {ticker} — too few sequences ({max(n_seq, 0)})")
        return False

    # Chronological split: train | validation | test.
    # The scaler only sees rows used by training windows.
    split_index = int(n_seq * (1 - TEST_SIZE))
    val_index = int(n_seq * (1 - TEST_SIZE - VAL_SIZE))
    scaler = MinMaxScaler().fit(features[:val_index + SEQ_LENGTH - 1])
    features_scaled = scaler.transform(features)

    X, y = create_sequences(features_scaled, targets, SEQ_LENGTH)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    torch.manual_seed(42)
    model = LSTMModel(input_size=len(FEATURE_COLUMNS))
    fit_info = fit_model(model, X[:val_index], y[:val_index],
                         X[val_index:split_index], y[val_index:split_index])
    print(f"  Kept epoch {fit_info['best_epoch']} of {fit_info['epochs_run']}")

    # Checked on data the model and the early stopping never saw, then saved
    metrics = evaluate_model(model, X[split_index:], y[split_index:])
    metrics.update(fit_info)

    save_lstm_model(model, ticker=ticker, scaler=scaler, meta={
        "ticker": ticker,
        "feature_columns": FEATURE_COLUMNS,
        "seq_length": SEQ_LENGTH,
        "train_start": str(df.index[0].date()),
        "train_end": str(df.index[val_index + SEQ_LENGTH - 2].date()),
        "test_start": str(df.index[split_index + SEQ_LENGTH - 1].date()),
        "data_end": str(df.index[-1].date()),
        "validation": metrics,
    })

    return True


def train_all(force_retrain: bool = False):
    """Train LSTM models for all stocks in DEFAULT_ASSETS."""
    from app.config import DEFAULT_ASSETS

    print(f"Training LSTM models for {len(DEFAULT_ASSETS)} stocks...")
    print(f"Stocks: {', '.join(DEFAULT_ASSETS)}\n")

    regime = training_regime_series()

    results = {}
    for ticker in DEFAULT_ASSETS:
        success = train_single_stock(ticker, force_retrain=force_retrain, regime=regime)
        results[ticker] = "OK" if success else "FAILED"

    # Summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    for ticker, status in results.items():
        print(f"  {ticker:20s} — {status}")

    ok_count = sum(1 for s in results.values() if s == "OK")
    print(f"\n{ok_count}/{len(DEFAULT_ASSETS)} models trained successfully.")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train LSTM models")
    parser.add_argument("--ticker", type=str, default=None, help="Train a single ticker (default: all)")
    parser.add_argument("--force", action="store_true", help="Force retrain even if model exists")
    args = parser.parse_args()

    if args.ticker:
        train_single_stock(args.ticker, force_retrain=args.force)
    else:
        train_all(force_retrain=args.force)
