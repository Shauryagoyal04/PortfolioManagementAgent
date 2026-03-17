import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np
import pandas as pd
from services.regime_detection import detect_market_regime
from services.visualization import plot_predictions, plot_portfolio, plot_market_regimes
from services.backtest import backtest_strategy
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from models.lstm_model import LSTMModel, save_lstm_model
from services.feature_engineering import add_features
from services.data_services import fetch_stock_data, load_stock_data, fetch_stock_data_by_date
import math

SEQ_LENGTH = 20
TEST_SIZE = 0.2
EPOCHS = 30

def create_sequences(features, targets, seq_length):
    X, y = [], []

    for i in range(len(features) - seq_length):
        X.append(features[i:i+seq_length])
        y.append(targets[i+seq_length])

    return np.array(X), np.array(y)

def evaluate_model(model, X_test, y_test):
    model.eval()

    with torch.no_grad():
        predictions = model(X_test).squeeze().numpy()

    actuals = y_test.numpy()

    # Metrics
    mse = mean_squared_error(actuals, predictions)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(actuals, predictions)

    # Directional Accuracy
    predicted_direction = np.sign(predictions)
    actual_direction = np.sign(actuals)

    directional_accuracy = np.mean(predicted_direction == actual_direction)

    print("\n📊 Evaluation Metrics:")
    print(f"MSE  : {mse:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"MAE  : {mae:.6f}")
    print(f"Directional Accuracy: {directional_accuracy * 100:.2f}%")

    return predictions, actuals

def train():

    from app.config import TRAIN_START, TRAIN_END

    print("Fetching Training Data (2000-2020)...")
    try:
        df = load_stock_data("RELIANCE.NS_train")
    except FileNotFoundError:
        df = fetch_stock_data_by_date("RELIANCE.NS", start=TRAIN_START, end=TRAIN_END, save_suffix="_train")

    print("Generating Features...")
    df = add_features(df)

    print("Detecting Market Regime...")
    df = detect_market_regime(df)

    feature_columns = ['Return', 'MA_10', 'MA_50', 'Volatility', 'RSI', 'regime']
    target_column = 'Target'

    features = df[feature_columns].values
    targets = df[target_column].values

    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    X, y = create_sequences(features_scaled, targets, SEQ_LENGTH)

    split_index = int(len(X) * (1 - TEST_SIZE))

    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    input_size = len(feature_columns)
    model = LSTMModel(input_size=input_size)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("\nTraining LSTM Model...\n")

    for epoch in range(EPOCHS):
        model.train()

        output = model(X_train)
        loss = criterion(output.squeeze(), y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {loss.item():.6f}")

    save_lstm_model(model)
    print("\nModel saved successfully.")

    predictions, actuals = evaluate_model(model, X_test, y_test)

    print("\nRunning Backtest...")

    portfolio_values, results = backtest_strategy(predictions, actuals)

    print("\n📈 Backtest Results")

    for key, value in results.items():
        print(f"{key}: {value:.4f}")

    plot_predictions(predictions, actuals)
    plot_portfolio(portfolio_values)
    plot_market_regimes(df)

    return model, predictions, actuals


if __name__ == "__main__":
    train()