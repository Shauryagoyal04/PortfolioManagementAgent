import json, os, re

_here = os.path.dirname(os.path.abspath(__file__))
saved_dir = os.path.join(_here, "models", "saved")
ticker_file = os.path.join(_here, "data", "nifty500_tickers.json")

model_tickers = set()
for f in os.listdir(saved_dir):
    m = re.match(r"lstm_(.+)_NS\.pt$", f)
    if m:
        model_tickers.add(m.group(1))

with open(ticker_file) as f:
    tickers = json.load(f)

def normalize(ticker):
    base = ticker.replace(".NS", "")
    return re.sub(r"[^A-Z0-9]", "_", base)

seen = set()
filtered = []
for t in tickers:
    norm = normalize(t)
    if norm in model_tickers and norm not in seen:
        seen.add(norm)
        filtered.append(t)

print(f"Original: {len(tickers)} entries -> Filtered: {len(filtered)} unique tickers with models")
with open(ticker_file, "w") as f:
    json.dump(filtered, f, indent=2)
print("nifty500_tickers.json updated.")
