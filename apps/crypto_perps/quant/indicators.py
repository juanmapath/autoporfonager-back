"""
Pure quantitative indicators and signal logic for TF_210_ATRSL (8h Binance USD-M Perps).

Maintains 100% mathematical parity (< 1e-6) with base-docs/crypto/realistic_engine.py
and base-docs/crypto/strategies.py (using adjust=False on all EWMs/DEMAs).
"""
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

TF_210_ATRSL_PARAMS: Dict = {
    "interval": "8h",
    "dema1": 42,            # ~14 days on 8h
    "dema2": 210,           # ~70 days on 8h (ratio 5x)
    "zscore_period": 48,    # ~16 days on 8h
    "smaz": 27,             # ~9 days on 8h
    "z_threshold": 1.0,     # 1 std dev
    "atr_period": 14,       # Wilder ATR(14)
    "sl_atr_mult": 3.5,     # Catastrophic Stop Loss = 3.5 * ATR(14)
    "tp_pct": None,         # No fixed Take Profit
    "min_warmup_bars": 350, # Minimum closed 8h bars required for DEMA(210) convergence
}

RECOMMENDED_UNIVERSE = [
    # Core Trend (50%)
    ("ETHUSDT", "CoreTrend"),
    ("SOLUSDT", "CoreTrend"),
    ("XRPUSDT", "CoreTrend"),
    ("SUIUSDT", "CoreTrend"),
    ("LINKUSDT", "CoreTrend"),
    ("AVAXUSDT", "CoreTrend"),
    # Memes Liquidas (30%)
    ("DOGEUSDT", "Meme"),
    ("1000PEPEUSDT", "Meme"),
    ("1000BONKUSDT", "Meme"),
    # IA / Infraestructura (20%)
    ("TAOUSDT", "AI"),
    ("WLDUSDT", "AI"),
    # Opcional Core
    ("ADAUSDT", "CoreTrend"),
]


def calc_dema(series: pd.Series, window: int) -> pd.Series:
    ema1 = series.ewm(span=window, adjust=False).mean()
    ema2 = ema1.ewm(span=window, adjust=False).mean()
    return 2.0 * ema1 - ema2


def calc_zscore(series: pd.Series, window: int) -> pd.Series:
    ma = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    return (series - ma) / std.replace(0.0, np.nan)


def calc_slope_3(series: pd.Series) -> pd.Series:
    """Exact OLS slope for window=3: (y[t] - y[t-2]) / 2.0."""
    return (series - series.shift(2)) / 2.0


def calc_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / window, adjust=False).mean()


def build_tf_signals(
    df: pd.DataFrame,
    dema1: int = TF_210_ATRSL_PARAMS["dema1"],
    dema2: int = TF_210_ATRSL_PARAMS["dema2"],
    zscore_period: int = TF_210_ATRSL_PARAMS["zscore_period"],
    smaz: int = TF_210_ATRSL_PARAMS["smaz"],
    z_threshold: float = TF_210_ATRSL_PARAMS["z_threshold"],
    atr_period: int = TF_210_ATRSL_PARAMS["atr_period"],
) -> pd.DataFrame:
    """
    Computes exact TF_210_ATRSL indicators and boolean signal columns.
    Expects columns: Open, High, Low, Close (sorted ascending by time).
    """
    d = df.copy()
    d["DEMA1"] = calc_dema(d["Close"], dema1)
    d["DEMA2"] = calc_dema(d["Close"], dema2)
    d["zscore"] = calc_zscore(d["Close"], zscore_period)
    d["zDEMA"] = calc_dema(d["zscore"], smaz)
    d["zdema_slope"] = calc_slope_3(d["zDEMA"])
    d["ATR"] = calc_atr(d, atr_period)

    d["cond_signal_long"] = (
        ((d["DEMA1"] > d["DEMA2"]) & (d["zDEMA"] > z_threshold))
        | ((d["DEMA1"] > d["DEMA2"]) & (d["zDEMA"] < z_threshold) & (d["zdema_slope"] > 0))
    )
    d["cond_signal_short"] = (
        ((d["DEMA1"] < d["DEMA2"]) & (d["zDEMA"] < -z_threshold))
        | ((d["DEMA1"] < d["DEMA2"]) & (d["zDEMA"] > -z_threshold) & (d["zdema_slope"] < 0))
    )
    d["cond_out_long"] = ~d["cond_signal_long"]
    d["cond_out_short"] = ~d["cond_signal_short"]

    d = d.dropna(subset=["DEMA2", "zDEMA", "zdema_slope", "ATR"]).reset_index(drop=True)
    return d


@dataclass
class SignalSnapshot:
    close: float
    dema1: float
    dema2: float
    zscore: float
    zdema: float
    zdema_slope: float
    prev_zdema_slope: float
    atr: float
    cond_signal_long: bool
    cond_signal_short: bool
    cond_out_long: bool
    cond_out_short: bool
    active_side: int                 # +1, -1, or 0
    signal_age_bars: int             # Consecutive 8h bars active_side has been True
    signal_origin_close: float       # Close of bar where current streak started
    extension_atr: float             # Signed distance from signal_origin_close in ATR units
    momentum_accelerating: bool      # zdema_slope aligned and accelerating vs previous bar
    bars_count: int

    def to_diagnostics(self) -> Dict:
        data = asdict(self)
        for k in ("close", "dema1", "dema2", "zscore", "zdema", "zdema_slope",
                  "prev_zdema_slope", "atr", "signal_origin_close", "extension_atr"):
            if data[k] is not None and np.isfinite(data[k]):
                data[k] = round(float(data[k]), 8)
        return data


def evaluate_latest_signal(df: pd.DataFrame) -> Optional[SignalSnapshot]:
    """
    Evaluates TF_210_ATRSL on the full candle DataFrame (including the current
    pre-close forming bar at HH:57 UTC if provided as the final row) and returns
    the latest SignalSnapshot with streak age and ATR extension metadata.
    """
    if df is None or len(df) < 60:
        return None

    sig_df = build_tf_signals(df)
    if len(sig_df) < 2:
        return None

    last = sig_df.iloc[-1]
    prev = sig_df.iloc[-2]

    sig_l = bool(last["cond_signal_long"])
    sig_s = bool(last["cond_signal_short"])
    active_side = 1 if (sig_l and not sig_s) else (-1 if (sig_s and not sig_l) else 0)

    age = 0
    origin_close = float(last["Close"])
    if active_side != 0:
        col = "cond_signal_long" if active_side == 1 else "cond_signal_short"
        arr = sig_df[col].values
        idx = len(arr) - 1
        while idx >= 0 and bool(arr[idx]):
            age += 1
            idx -= 1
        origin_idx = max(0, len(arr) - age)
        origin_close = float(sig_df["Close"].iloc[origin_idx])

    atr_val = float(last["ATR"])
    close_val = float(last["Close"])
    ext_atr = (
        active_side * (close_val - origin_close) / atr_val
        if (active_side != 0 and atr_val > 0)
        else 0.0
    )

    slope_now = float(last["zdema_slope"])
    slope_prev = float(prev["zdema_slope"])
    if active_side == 1:
        accel = slope_now > 0.0 and slope_now > slope_prev
    elif active_side == -1:
        accel = slope_now < 0.0 and slope_now < slope_prev
    else:
        accel = False

    return SignalSnapshot(
        close=close_val,
        dema1=float(last["DEMA1"]),
        dema2=float(last["DEMA2"]),
        zscore=float(last["zscore"]),
        zdema=float(last["zDEMA"]),
        zdema_slope=slope_now,
        prev_zdema_slope=slope_prev,
        atr=atr_val,
        cond_signal_long=sig_l,
        cond_signal_short=sig_s,
        cond_out_long=bool(last["cond_out_long"]),
        cond_out_short=bool(last["cond_out_short"]),
        active_side=active_side,
        signal_age_bars=age,
        signal_origin_close=origin_close,
        extension_atr=float(ext_atr),
        momentum_accelerating=bool(accel),
        bars_count=len(df),
    )


def evaluate_smart_cold_start(
    snapshot: SignalSnapshot,
    max_age_bars: int = 15,
    max_ext_atr: float = 2.0,
) -> Tuple[bool, str]:
    """
    Empirical Smart Cold-Start filter applied ONLY on the first evaluation of a newly
    activated symbol (when cold_start_checked is False and a signal is already ON):
      - Fresh signal (age == 1): allowed.
      - Young & unextended (age <= max_age_bars AND extension_atr <= max_ext_atr): allowed.
      - Young & momentum accelerating (age <= max_age_bars AND momentum_accelerating): allowed.
      - Mature or overextended: blocked until the signal resets and triggers a fresh cycle.
    """
    if snapshot.active_side == 0:
        return True, "flat_no_signal"
    if snapshot.signal_age_bars <= 1:
        return True, "fresh_signal_bar_1"
    if snapshot.signal_age_bars <= max_age_bars and snapshot.extension_atr <= max_ext_atr:
        return True, f"young_unextended(age={snapshot.signal_age_bars},ext={snapshot.extension_atr:.2f}ATR)"
    if snapshot.signal_age_bars <= max_age_bars and snapshot.momentum_accelerating:
        return True, f"young_accelerating(age={snapshot.signal_age_bars},ext={snapshot.extension_atr:.2f}ATR)"
    return (
        False,
        f"cold_start_blocked(age={snapshot.signal_age_bars}>{max_age_bars}_or_ext={snapshot.extension_atr:.2f}ATR>{max_ext_atr})",
    )
