import torch
import torch.nn as nn
import os
import re

MODELS_DIR = "models/saved"


class LSTMModel(nn.Module):

    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)

        return out


def _safe_ticker(ticker: str) -> str:
    """Convert ticker like 'RELIANCE.NS' to safe filename 'RELIANCE_NS'."""
    return re.sub(r'[^A-Za-z0-9_]', '_', ticker)


def get_model_path(ticker: str) -> str:
    """Get the saved model path for a specific ticker."""
    return os.path.join(MODELS_DIR, f"lstm_{_safe_ticker(ticker)}.pt")


def save_lstm_model(model, ticker: str = None, path: str = None):
    if path is None:
        if ticker is None:
            path = os.path.join(MODELS_DIR, "lstm_model.pt")
        else:
            path = get_model_path(ticker)

    os.makedirs(os.path.dirname(path), exist_ok=True)

    torch.save({
        "input_size": model.input_size,
        "hidden_size": model.hidden_size,
        "num_layers": model.num_layers,
        "state_dict": model.state_dict(),
    }, path)

    print(f"LSTM model saved to {path}")


def load_lstm_model(ticker: str = None, path: str = None):
    if path is None:
        if ticker is None:
            path = os.path.join(MODELS_DIR, "lstm_model.pt")
        else:
            path = get_model_path(ticker)

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    model = LSTMModel(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model


def has_trained_model(ticker: str) -> bool:
    """Check if a trained LSTM model exists for the given ticker."""
    return os.path.exists(get_model_path(ticker))


def list_trained_models() -> list:
    """Return list of tickers that have trained LSTM models."""
    if not os.path.exists(MODELS_DIR):
        return []
    tickers = []
    for f in os.listdir(MODELS_DIR):
        if f.startswith("lstm_") and f.endswith(".pt") and f != "lstm_model.pt":
            # Reverse the safe name — not perfect but sufficient for display
            name = f[5:-3]  # strip "lstm_" and ".pt"
            tickers.append(name)
    return tickers


def predict_lstm(model, data_tensor):

    model.eval()
    with torch.no_grad():
        prediction = model(data_tensor)

    return prediction.numpy()
