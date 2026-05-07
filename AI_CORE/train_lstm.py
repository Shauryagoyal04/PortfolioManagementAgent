"""
Train LSTM models for all stocks in the asset universe.
Each stock gets its own model saved as lstm_{TICKER}.pt.
Dynamically picks up whatever tickers are in DEFAULT_ASSETS.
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

from models.lstm_model import LSTMModel, save_lstm_model, has_trained_model
from services.feature_engineering import add_features
from services.regime_detection import detect_market_regime
from services.data_services import load_stock_data, fetch_stock_data_by_date

SEQ_LENGTH = 20
TEST_SIZE = 0.2
EPOCHS = 30
FEATURE_COLUMNS = ['Return', 'MA_10', 'MA_50', 'Volatility', 'RSI', 'regime']


def create_sequences(features, targets, seq_length):
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i:i + seq_length])
        y.append(targets[i + seq_length])
    return np.array(X), np.array(y)


def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        predictions = model(X_test).squeeze().numpy()

    actuals = y_test.numpy()

    mse = mean_squared_error(actuals, predictions)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(actuals, predictions)

    predicted_direction = np.sign(predictions)
    actual_direction = np.sign(actuals)
    directional_accuracy = np.mean(predicted_direction == actual_direction)

    print(f"  MSE: {mse:.6f} | RMSE: {rmse:.6f} | MAE: {mae:.6f} | DirAcc: {directional_accuracy*100:.1f}%")

    return predictions, actuals


def train_single_stock(ticker: str, force_retrain: bool = False):
    """Train an LSTM model for a single stock. Returns True on success."""
    from app.config import TRAIN_START, TRAIN_END

    if not force_retrain and has_trained_model(ticker):
        print(f"[SKIP] {ticker} — model already exists. Use force_retrain=True to retrain.")
        return True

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

    # Feature engineering + regime detection
    df = add_features(df)
    df = detect_market_regime(df)

    features = df[FEATURE_COLUMNS].values
    targets = df['Target'].values

    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    X, y = create_sequences(features_scaled, targets, SEQ_LENGTH)

    if len(X) < 50:
        print(f"[FAIL] {ticker} — too few sequences ({len(X)})")
        return False

    split_index = int(len(X) * (1 - TEST_SIZE))
    X_train = torch.tensor(X[:split_index], dtype=torch.float32)
    y_train = torch.tensor(y[:split_index], dtype=torch.float32)
    X_test = torch.tensor(X[split_index:], dtype=torch.float32)
    y_test = torch.tensor(y[split_index:], dtype=torch.float32)

    model = LSTMModel(input_size=len(FEATURE_COLUMNS))
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        output = model(X_train)
        loss = criterion(output.squeeze(), y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{EPOCHS}, Loss: {loss.item():.6f}")

    # Save per-stock model
    save_lstm_model(model, ticker=ticker)

    # Evaluate
    evaluate_model(model, X_test, y_test)

    return True


def train_all(force_retrain: bool = False):
    """Train LSTM models for all stocks in DEFAULT_ASSETS."""
    from app.config import DEFAULT_ASSETS

    print(f"Training LSTM models for {len(DEFAULT_ASSETS)} stocks...")
    print(f"Stocks: {', '.join(DEFAULT_ASSETS)}\n")

    results = {}
    for ticker in DEFAULT_ASSETS:
        success = train_single_stock(ticker, force_retrain=force_retrain)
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
