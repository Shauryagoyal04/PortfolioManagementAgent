import matplotlib.pyplot as plt
import numpy as np


def plot_predictions(predictions, actuals):

    plt.figure(figsize=(12,6))

    plt.plot(actuals, label="Actual Returns")
    plt.plot(predictions, label="Predicted Returns")

    plt.title("Predicted vs Actual Returns")
    plt.xlabel("Time")
    plt.ylabel("Return")

    plt.legend()
    plt.show()



def plot_portfolio(portfolio_values):

    plt.figure(figsize=(12,6))

    plt.plot(portfolio_values)

    plt.title("Portfolio Value Over Time")
    plt.xlabel("Trading Days")
    plt.ylabel("Portfolio Value")

    plt.show()



def plot_market_regimes(df):

    plt.figure(figsize=(12,6))

    plt.scatter(df.index, df["Close"], c=df["regime"], cmap="viridis")

    plt.title("Market Regime Detection")
    plt.xlabel("Time")
    plt.ylabel("Price")

    plt.colorbar(label="Market Regime")

    plt.show()