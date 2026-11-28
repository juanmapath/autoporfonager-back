"""
Datos del backtest de ranking (05a §4.1): barras de Yahoo con cierre sin ajustar (señales, como la
tabla Bar del vivo) y cierre ajustado (retornos de la cartera, incluye dividendos), empalme con
proxies, calendario NYSE y fechas de rebalanceo vectorizadas (mismas reglas que
`core.market_time.is_last_business_day`).
"""
import logging
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
ADJ = "AdjClose"
_CACHE: Dict[tuple, pd.DataFrame] = {}


def download_bars(symbol: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """OHLCV sin ajustar + AdjClose. DataFrame vacío si Yahoo no tiene datos."""
    key = (symbol, start, end)
    if key in _CACHE:
        return _CACHE[key]
    import yfinance as yf

    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if end else None
    try:
        raw = yf.download(symbol, start=start, end=end_excl, progress=False, auto_adjust=False)
    except Exception as e:  # red, ticker inexistente...
        logger.warning(f"ranking_backtest: sin datos de {symbol}: {e}")
        raw = pd.DataFrame()
    df = normalize_frame(raw)
    _CACHE[key] = df
    return df


def normalize_frame(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS + [ADJ])
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={"Adj Close": ADJ})
    if ADJ not in df.columns:
        df[ADJ] = df["Close"]
    for c in PRICE_COLUMNS:
        if c not in df.columns:
            df[c] = df["Close"] if c != "Volume" else 0.0
    df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
    df = df[PRICE_COLUMNS + [ADJ]].astype(float)
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    return df[~df.index.duplicated(keep="last")].sort_index()


def splice(main: pd.DataFrame, proxy: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[pd.Timestamp]]:
    """Antes del primer día de `main` usa `proxy` escalado al primer cierre común (precios y AdjClose
    con su propio factor). Devuelve (serie empalmada, fecha de empalme)."""
    if proxy is None or proxy.empty:
        return main, None
    if main is None or main.empty:
        return proxy.copy(), None
    first = main.index[0]
    before = proxy[proxy.index < first]
    if before.empty:
        return main, None
    anchor = proxy[proxy.index <= first]["Close"].iloc[-1]
    anchor_adj = proxy[proxy.index <= first][ADJ].iloc[-1]
    k = float(main["Close"].iloc[0]) / float(anchor)
    k_adj = float(main[ADJ].iloc[0]) / float(anchor_adj)
    scaled = before.copy()
    for c in ("Open", "High", "Low", "Close"):
        scaled[c] = before[c] * k
    scaled[ADJ] = before[ADJ] * k_adj
    common = main["Volume"].iloc[:60].mean()
    pv = before["Volume"].tail(60).mean()
    scaled["Volume"] = before["Volume"] * (common / pv) if pv and np.isfinite(pv) and pv > 0 else 0.0
    return pd.concat([scaled, main]).sort_index(), first


def align_to_calendar(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Reindexa al calendario NYSE desde el primer dato del activo (último cierre disponible si un día
    falta, p. ej. BTC que cotiza 7 días o un hueco de datos). Antes del primer dato: fuera."""
    if df is None or df.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS + [ADJ], index=pd.DatetimeIndex([]))
    cal = calendar[calendar >= df.index[0]]
    out = df.reindex(df.index.union(cal)).ffill().reindex(cal)
    out["Volume"] = df["Volume"].reindex(cal).fillna(0.0)
    return out.dropna(subset=["Close"])


def nyse_trading_days(start, end) -> pd.DatetimeIndex:
    try:
        import pandas_market_calendars as mcal

        sched = mcal.get_calendar("XNYS").schedule(start_date=pd.Timestamp(start), end_date=pd.Timestamp(end))
        return pd.DatetimeIndex(sched.index).normalize()
    except Exception:  # sin la librería: lunes a viernes (mismo fallback que is_trading_day)
        return pd.bdate_range(start, end)


_PERIOD_MONTHS = {"quarterly": (3, 6, 9, 12), "quarterly_earnings": (2, 5, 8, 11)}


def rebalance_flags(index: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    """True en las fechas de `index` que son el último día hábil NYSE de su periodo, con las mismas
    reglas que `is_last_business_day` (una sola consulta al calendario para todo el rango)."""
    n = len(index)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if frequency == "never":
        return np.zeros(n, dtype=bool)
    key = (index[0], index[-1], n, frequency)
    if key in _FLAGS_CACHE and len(_FLAGS_CACHE[key][0]) == n and _FLAGS_CACHE[key][0].equals(pd.DatetimeIndex(index)):
        return _FLAGS_CACHE[key][1].copy()
    out = _rebalance_flags(index, frequency)
    _FLAGS_CACHE[key] = (pd.DatetimeIndex(index), out)
    return out.copy()


_FLAGS_CACHE: Dict[tuple, tuple] = {}


def _rebalance_flags(index: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    n = len(index)
    days = nyse_trading_days(index[0], index[-1] + pd.Timedelta(days=100))
    trading = set(days)
    nxt = pd.Series(list(days[1:]) + [pd.NaT], index=days)
    out = np.zeros(n, dtype=bool)
    for i, d in enumerate(pd.DatetimeIndex(index).normalize()):
        if d not in trading:
            continue
        if frequency == "daily":
            out[i] = True
            continue
        nd = nxt.get(d)
        if nd is None or pd.isna(nd):
            continue
        if frequency == "weekly":
            # último hábil de la semana (lunes-domingo)
            out[i] = nd.isocalendar()[:2] != d.isocalendar()[:2]
        elif frequency == "monthly":
            out[i] = (nd.year, nd.month) != (d.year, d.month)
        elif frequency in _PERIOD_MONTHS:
            out[i] = d.month in _PERIOD_MONTHS[frequency] and (nd.year, nd.month) != (d.year, d.month)
    return out


def load_universe(symbols: Iterable[str], start: str, end: Optional[str] = None,
                  proxies: Optional[Dict[str, str]] = None, calendar_symbol: str = "QQQ",
                  ) -> Tuple[Dict[str, pd.DataFrame], pd.DatetimeIndex, List[dict]]:
    """Barras de cada símbolo (con proxy si se indica) alineadas al calendario del benchmark."""
    proxies = proxies or {}
    cal_df = download_bars(calendar_symbol, start, end)
    if cal_df.empty:
        raise ValueError(f"Sin datos del calendario ({calendar_symbol}).")
    calendar = cal_df.index
    bars, splices = {}, []
    for sym in symbols:
        df = download_bars(sym, start, end)
        if sym in proxies:
            df, at = splice(df, download_bars(proxies[sym], start, end))
            if at is not None:
                splices.append({"symbol": sym, "proxy": proxies[sym], "until": str(at.date())})
        if df.empty:
            raise ValueError(f"Sin datos de {sym} en Yahoo Finance.")
        bars[sym] = align_to_calendar(df, calendar)
    return bars, calendar, splices


def rate_series(start: str, end: Optional[str] = None, symbol: str = "^IRX") -> Optional[pd.Series]:
    df = download_bars(symbol, start, end)
    return None if df.empty else df["Close"]
