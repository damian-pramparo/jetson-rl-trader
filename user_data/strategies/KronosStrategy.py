"""Kronos zero-shot como señal. Long only, spot, velas de 1h. Experimental."""
import csv
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from freqtrade.strategy import IStrategy

logger = logging.getLogger(__name__)

LOOKBACK = 400
HORIZON = 4          # velas hacia adelante
SAMPLES = 10         # trayectorias que Kronos promedia
BATCH = 16           # solo backtest
COLS = ["open", "high", "low", "close", "volume"]


class KronosStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1h"
    can_short = False
    process_only_new_candles = True
    startup_candle_count = LOOKBACK

    stoploss = -0.05
    minimal_roi = {"0": 10}  # sin take profit fijo: sale la señal o el stop
    use_exit_signal = True

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "emergency_exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": True,  # el stop queda en Binance si se apaga la Jetson
    }

    @property
    def protections(self):
        return [
            {"method": "CooldownPeriod", "stop_duration_candles": 2},
            {"method": "MaxDrawdown", "lookback_period_candles": 720,
             "trade_limit": 2, "stop_duration_candles": 720,
             "max_allowed_drawdown": 0.20},
        ]

    _predictor = None

    def _load(self):
        if self._predictor is None:
            import torch
            from model import Kronos, KronosPredictor, KronosTokenizer

            torch.manual_seed(int(os.getenv("KRONOS_SEED", "42")))
            tok = KronosTokenizer.from_pretrained(
                os.getenv("KRONOS_TOKENIZER", "NeoQuasar/Kronos-Tokenizer-base"))
            net = Kronos.from_pretrained(os.getenv("KRONOS_MODEL", "NeoQuasar/Kronos-small"))
            tok.eval()
            net.eval()
            self._predictor = KronosPredictor(net, tok, max_context=512)
        return self._predictor

    def _predict_returns(self, df: pd.DataFrame, ends: list) -> list:
        """Retorno esperado a HORIZON velas, usando solo datos hasta cada índice."""
        xs, x_ts, y_ts = [], [], []
        dates = df["date"].dt.tz_localize(None)
        for i in ends:
            window = slice(i - LOOKBACK + 1, i + 1)
            xs.append(df.iloc[window][COLS].reset_index(drop=True))
            x_ts.append(dates.iloc[window].reset_index(drop=True))
            y_ts.append(pd.Series(pd.date_range(
                dates.iloc[i] + pd.Timedelta(hours=1), periods=HORIZON, freq="1h")))
        preds = self._load().predict_batch(
            xs, x_ts, y_ts, pred_len=HORIZON, T=1.0, top_p=0.9,
            sample_count=SAMPLES, verbose=False)
        return [float(p["close"].iloc[-1] / df["close"].iloc[i] - 1) for p, i in zip(preds, ends)]

    def populate_indicators(self, df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df["pred_return"] = np.nan
        if len(df) < LOOKBACK:
            return df
        live = self.dp.runmode.value in ("live", "dry_run")
        ends = [len(df) - 1] if live else list(range(LOOKBACK - 1, len(df)))
        col = df.columns.get_loc("pred_return")
        for k in range(0, len(ends), BATCH):
            chunk = ends[k:k + BATCH]
            df.iloc[chunk, col] = self._predict_returns(df, chunk)
        if live:
            self._log(df.iloc[-1], metadata["pair"])
        return df

    def _log(self, row, pair):
        path = Path(self.config["user_data_dir"]) / "predicciones.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["vela", "par", "close", "pred_return"])
            w.writerow([row["date"].isoformat(), pair, row["close"], row["pred_return"]])
        logger.info("%s pred_return=%.4f%%", pair, 100 * row["pred_return"])

    def populate_entry_trend(self, df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        threshold = float(os.getenv("KRONOS_THRESHOLD", "0.004"))
        df.loc[(df["pred_return"] > threshold) & (df["volume"] > 0), "enter_long"] = 1
        return df

    def populate_exit_trend(self, df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df.loc[(df["pred_return"] < 0) & (df["volume"] > 0), "exit_long"] = 1
        return df
