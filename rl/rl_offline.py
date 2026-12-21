"""Offline RL (Double DQN + penalidad CQL), decide cada 4h sobre velas de 1h. Spot, long o fuera."""
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn

FEE = 0.001  # por lado
GAMMA = 0.99


def load(path, kronos=None, cada=4):
    df = pd.read_feather(path)
    c = df["close"]
    r = np.log(c).diff()
    vol = r.rolling(168).std()
    f = {f"ret{h}": np.log(c / c.shift(h)) / (vol * np.sqrt(h)) for h in (1, 4, 24, 168)}
    f["vol"] = r.rolling(24).std() / vol - 1
    f["rango"] = (df["high"] - df["low"]) / c / vol
    lv = np.log1p(df["volume"])
    f["volumen"] = (lv - lv.rolling(168).mean()) / lv.rolling(168).std()
    f["rsi"] = r.clip(lower=0).rolling(14).sum() / r.abs().rolling(14).sum() - 0.5
    f["hora_sin"] = np.sin(2 * np.pi * df["date"].dt.hour / 24)
    f["hora_cos"] = np.cos(2 * np.pi * df["date"].dt.hour / 24)
    if kronos:  # solo quedan las velas que ya tienen predicción
        k = pd.read_csv(kronos)
        k["date"] = pd.to_datetime(k["date"], utc=True)
        s = df[["date"]].merge(k.drop_duplicates("date"), on="date", how="left")["pred_return"]
        f["kronos"] = s.values / (vol * 2)
    out = pd.DataFrame(f).clip(-5, 5)
    out["next"] = r.rolling(cada).sum().shift(-cada)  # retorno hasta la próxima decisión: solo reward
    out["date"] = df["date"]
    out = out[out.date.dt.hour % cada == cada - 1]  # se decide al cierre de cada bloque
    return out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def split(df, start, end):
    d = df[(df.date >= start) & (df.date < end)]
    x = torch.tensor(d.drop(columns=["next", "date"]).values, dtype=torch.float32)
    return x, torch.tensor(d["next"].values, dtype=torch.float32)


def transitions(x, ret):
    """El mercado no depende de la acción: se enumeran las 2 posiciones x 2 acciones."""
    n = len(x) - 1
    S, A, R, S2 = [], [], [], []
    for pos in (0.0, 1.0):
        for a in (0, 1):
            S.append(torch.cat([x[:n], torch.full((n, 1), pos)], 1))
            S2.append(torch.cat([x[1:], torch.full((n, 1), float(a))], 1))
            A.append(torch.full((n,), a))
            R.append(100 * (a * ret[:n] - FEE * abs(a - pos)))
    return tuple(torch.cat(v) for v in (S, A, R, S2))


def net(n_in):
    return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


def train(data, seed, steps, alpha):
    torch.manual_seed(seed)
    S, A, R, S2 = data
    q, target = net(S.shape[1]), net(S.shape[1])
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=3e-4, weight_decay=1e-4)
    for step in range(steps):
        i = torch.randint(len(S), (512,))
        with torch.no_grad():
            best = q(S2[i]).argmax(1, keepdim=True)
            y = R[i] + GAMMA * target(S2[i]).gather(1, best).squeeze(1)
        qs = q(S[i])
        qa = qs.gather(1, A[i, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(qa, y) + alpha * (qs.logsumexp(1) - qa).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p, t in zip(q.parameters(), target.parameters()):
                t.lerp_(p, 0.005)
    return q


@torch.no_grad()
def run_policy(q, x):
    both = [q(torch.cat([x, torch.full((len(x), 1), p)], 1)).argmax(1).numpy() for p in (0.0, 1.0)]
    pos, acts = 0, np.zeros(len(x))
    for t in range(len(x)):
        pos = both[pos][t]
        acts[t] = pos
    return acts


def metrics(acts, ret):
    turn = np.abs(np.diff(acts, prepend=0))
    pnl = acts * ret.numpy() - FEE * turn
    eq = np.exp(np.cumsum(pnl))
    dd = 1 - eq / np.maximum.accumulate(np.maximum(eq, 1))
    return {"retorno_%": 100 * (eq[-1] - 1), "max_dd_%": 100 * dd.max(),
            "operaciones": int((np.diff(acts, prepend=0) == 1).sum()),
            "en_mercado_%": 100 * acts.mean()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/freqtrade/user_data/data/binance")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--kronos", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)  # deja CPU libre para el bot
    rows = []
    for pair in ("BTC_USDT", "ETH_USDT"):
        df = load(f"{args.data}/{pair}-1h.feather",
                  f"{args.data}/../../kronos_{pair}.csv" if args.kronos else None)
        tag = "_kronos" if args.kronos else ""
        tr = split(df, "2021-01-01", "2025-01-01")
        sets = {"val2025": split(df, "2025-01-01", "2026-01-01"),
                "test2026": split(df, "2026-01-01", "2027-01-01")}
        data = transitions(*tr)
        print(pair, "velas train/val/test:", len(tr[0]), *[len(v[0]) for v in sets.values()], flush=True)
        for name, (x, ret) in sets.items():
            rows.append({"par": pair, "set": name, "politica": "comprar_y_mantener",
                         **metrics(np.ones(len(x)), ret)})
        for alpha in (0.0, 0.5):
            for seed in range(args.seeds):
                q = train(data, seed, args.steps, alpha)
                torch.save(q.state_dict(), f"{args.data}/../../rl_{pair}_a{alpha}_s{seed}{tag}.pt")
                for name, (x, ret) in sets.items():
                    acts = run_policy(q, x)
                    m = metrics(acts, ret)
                    # azar con la misma exposición y operaciones: desplazar las acciones en el tiempo
                    shifts = np.random.default_rng(0).integers(1, len(acts), 200)
                    azar = [metrics(np.roll(acts, k), ret)["retorno_%"] for k in shifts]
                    m["le_gana_al_azar_%"] = 100 * np.mean(m["retorno_%"] > np.array(azar))
                    rows.append({"par": pair, "set": name, "politica": f"cql_{alpha}", "seed": seed, **m})
                    print(pair, alpha, seed, name, {k: round(v, 1) for k, v in m.items()}, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"{args.data}/../../rl_resultados{tag}.csv", index=False)
    print(res.drop(columns="seed").groupby(["par", "set", "politica"]).median().round(1).to_string())
