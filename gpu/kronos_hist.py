"""Predicciones históricas de Kronos (GPU). Reanudable: agrega al CSV."""
import os, sys, time
import pandas as pd
import torch
from model import Kronos, KronosPredictor, KronosTokenizer

LOOKBACK, HORIZON, SAMPLES, BATCH = 400, 4, 10, int(os.getenv("BATCH", "4"))
COLS = ["open", "high", "low", "close", "volume"]
base = os.getenv("BASE", "/data")
assert torch.cuda.is_available(), "sin GPU"
torch.manual_seed(42)
tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").eval()
net = Kronos.from_pretrained("NeoQuasar/Kronos-small").eval()
pred = KronosPredictor(net, tok, device="cuda:0", max_context=512)

# Del más nuevo al más viejo: 2026 (test) y 2025 (validación) salen primero
for pair in ("BTC_USDT", "ETH_USDT"):
    df = pd.read_feather(f"{base}/data/binance/{pair}-1h.feather")
    dates = df["date"].dt.tz_localize(None)
    out = f"{base}/kronos_{pair}.csv"
    done = set(pd.read_csv(out)["date"]) if os.path.exists(out) else set()
    if not done:
        open(out, "w").write("date,pred_return\n")
    ends = [i for i in range(len(df) - 1, LOOKBACK - 2, -1)
            if df.date.iloc[i].year >= 2021 and df.date.iloc[i].hour % 4 == 3  # decisión cada 4 h
            and str(df.date.iloc[i]) not in done]
    t0 = time.time()
    for k in range(0, len(ends), BATCH):
        chunk = ends[k:k + BATCH]
        xs = [df.iloc[i - LOOKBACK + 1:i + 1][COLS].reset_index(drop=True) for i in chunk]
        xt = [dates.iloc[i - LOOKBACK + 1:i + 1].reset_index(drop=True) for i in chunk]
        yt = [pd.Series(pd.date_range(dates.iloc[i] + pd.Timedelta(hours=1), periods=HORIZON, freq="1h"))
              for i in chunk]
        res = pred.predict_batch(xs, xt, yt, pred_len=HORIZON, T=1.0, top_p=0.9,
                                 sample_count=SAMPLES, verbose=False)
        with open(out, "a") as f:
            for i, p in zip(chunk, res):
                f.write(f"{df.date.iloc[i]},{p['close'].iloc[-1] / df.close.iloc[i] - 1}\n")
        n = k + len(chunk)
        if k % (BATCH * 20) == 0:
            eta = (time.time() - t0) / n * (len(ends) - n) / 3600
            print(pair, n, "/", len(ends), f"faltan {eta:.1f} h", flush=True)
