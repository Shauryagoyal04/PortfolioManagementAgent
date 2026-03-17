import torch
import torch.nn as nn
import os

MODEL_PATH = "models/saved/lstm_model.pt"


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


def save_lstm_model(model, path=MODEL_PATH):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    torch.save({
        "input_size": model.input_size,
        "hidden_size": model.hidden_size,
        "num_layers": model.num_layers,
        "state_dict": model.state_dict(),
    }, path)

    print(f"LSTM model saved to {path}")


def load_lstm_model(path=MODEL_PATH):

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    model = LSTMModel(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model


def predict_lstm(model, data_tensor):

    model.eval()
    with torch.no_grad():
        prediction = model(data_tensor)

    return prediction.numpy()