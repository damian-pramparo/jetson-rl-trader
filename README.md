# jetson-rl-trader 🤖📉📈

**Reinforcement learning for crypto, on a $249-class edge board, with the losing runs left in.**

Most trading-bot repos show you one beautiful equity curve. This one shows you the baselines, the seeds and the fees.

- 🧠 **Offline RL**: Double DQN with an optional CQL penalty, in ~150 lines of plain PyTorch
- 🕯️ **Foundation model as state**: [Kronos](https://github.com/shiyu-coder/Kronos) forecasts as an RL feature (in progress)
- ⚡ **Runs on a Jetson Orin Nano Super**
- 🎲 **Honest evaluation**: 5 seeds, buy & hold, time-shifted random baseline, 0.1% fee per side
- 🔁 **Live loop**: Freqtrade + Kronos zero-shot, dry-run by default

## Status: the RL agent does not make money (yet)
First experiment: BTC/USDT, hourly decisions, no Kronos feature, 10 runs (5 seeds x CQL on/off).

| Period | Return (worst to best run) |
|---|---|
| 2025 (validation) | -46% to -10% |
| 2026 (test, to Dec 21) | -59% to -33% |

All 10 runs lost in both periods, with roughly 150 to 280 buys a year. Overtrading is the main suspect.

**Next:** decisions every 4 hours (the current code) plus the Kronos forecast as a feature.
Because 2026 results have already been seen, a clean confirmation will need new data.

## Why offline RL here
A tiny order barely moves the market, so from historical candles we can compute the reward of
every action in every state. The catch: there is only one past, so overfitting is the real enemy.

## Quick start
    cp .env.example .env
    docker compose up -d --build          # live loop, DRY RUN by default

    # data
    docker compose run --rm bot download-data --config /freqtrade/user_data/config.json \
      --timeframes 1h --timerange 20201201-

    # train and evaluate
    cp rl/rl_offline.py user_data/
    docker compose run --rm --entrypoint python bot /freqtrade/user_data/rl_offline.py

Optional Kronos history on the Jetson GPU (JetPack 6):

    docker build -t kronos-gpu -f gpu/Dockerfile.gpu gpu
    docker run --rm --runtime nvidia -e PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
      -v $PWD/user_data:/data -v $PWD/gpu:/work kronos-gpu python3 -u /work/kronos_hist.py
    # then run rl_offline.py with --kronos

## Caveats
- Kronos was probably pretrained on data overlapping the training and validation years.
- The RL simulator ignores slippage and stop losses.
- The live strategy trades the Kronos rule, **not** the RL agent, and has not been backtested.

## ⚠️ Disclaimer
Research code, not financial advice. You can lose all the money you put in.

MIT license. Kronos and Freqtrade have their own licenses (Freqtrade is GPL-3.0).
