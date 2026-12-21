"""Todo en Colab (runtime GPU): velas -> historial Kronos -> RL con y sin Kronos -> zip."""
import datetime as dt
import io, os, subprocess, sys, urllib.error, urllib.request, zipfile
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
UD = Path("/content/ud")
DATA = UD / "data" / "binance"
SHA = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
URL = "https://data.binance.vision/data/spot"


def fetch(url):
    try:
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    return pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6),
                       names=["t", "open", "high", "low", "close", "volume"])


def candles(sym):
    today = dt.datetime.now(dt.timezone.utc).date()
    parts = [fetch(f"{URL}/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip")
             for m in pd.period_range("2020-12", today, freq="M")[:-1]]
    parts += [fetch(f"{URL}/daily/klines/{sym}/1h/{sym}-1h-{d.date()}.zip")
              for d in pd.date_range(today.replace(day=1), today - dt.timedelta(1))]
    df = pd.concat([p for p in parts if p is not None], ignore_index=True)
    t = df.pop("t").astype("int64")
    t = t.where(t < 10**14, t // 1000)  # desde 2025 vienen en microsegundos
    df.insert(0, "date", pd.to_datetime(t, unit="ms", utc=True))
    return df


def sh(*cmd, **env):
    subprocess.run(cmd, check=True, env={**os.environ, **env})


DATA.mkdir(parents=True, exist_ok=True)
sh(sys.executable, "-m", "pip", "install", "-q", "einops")
if not Path("/content/kronos").exists():
    sh("git", "clone", "-q", "https://github.com/shiyu-coder/Kronos", "/content/kronos")
    sh("git", "-C", "/content/kronos", "checkout", "-q", SHA)
for pair in ("BTC_USDT", "ETH_USDT"):
    df = candles(pair.replace("_", ""))
    df.to_feather(DATA / f"{pair}-1h.feather")
    print(pair, len(df), "velas, hasta", df.date.iloc[-1], flush=True)

sh(sys.executable, "-u", str(REPO / "gpu" / "kronos_hist.py"),
   BASE=str(UD), BATCH="64", PYTHONPATH="/content/kronos")
rl = str(REPO / "rl" / "rl_offline.py")
sh(sys.executable, "-u", rl, "--data", str(DATA), "--kronos")
sh(sys.executable, "-u", rl, "--data", str(DATA))
with zipfile.ZipFile("/content/resultados.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in list(UD.glob("*.csv")):
        z.write(f, f.name)
print("LISTO: /content/resultados.zip", flush=True)
