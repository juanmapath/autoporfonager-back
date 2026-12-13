"""
Portfolio sizing modes (equal_weight, vol_target, vol_target_dd) and Binance
exchange filter quantization (stepSize, tickSize, minNotional).
"""
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_UP
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

BARS_PER_YEAR_8H = 1095.0  # 365 days * 3 bars/day


@dataclass
class WeightResult:
    weights: Dict[str, float]
    volatilities: Dict[str, Optional[float]]
    drawdown_pct: float
    dd_scale: float
    gross_weight: float


def compute_portfolio_weights(
    close_series_map: Dict[str, pd.Series],
    sizing_mode: str = "equal_weight",
    target_annual_vol: float = 0.45,
    vol_lookback_bars: int = 90,
    max_asset_weight: float = 0.30,
    max_gross_leverage: float = 1.25,
    current_equity: float = 1000.0,
    peak_equity: float = 1000.0,
    dd_scale_1: float = 0.15,
    dd_scale_2: float = 0.25,
) -> WeightResult:
    """
    Calculates target portfolio weights w_i across all active symbols in the universe.

    Modes:
      - equal_weight: w_i = 1 / N
      - vol_target: inverse 30-day realized annualized volatility capped at max_asset_weight
                    and normalized so sum(w_i) <= max_gross_leverage.
      - vol_target_dd: vol_target multiplied by drawdown circuit-breaker scale
                       (< dd_scale_1 -> 1.0, < dd_scale_2 -> 0.50, >= dd_scale_2 -> 0.25).
    """
    symbols = sorted(close_series_map.keys())
    n = len(symbols)
    if n == 0:
        return WeightResult(weights={}, volatilities={}, drawdown_pct=0.0, dd_scale=1.0, gross_weight=0.0)

    # Compute current drawdown from peak
    eff_peak = max(float(peak_equity), float(current_equity), 0.0)
    cur_dd = ((eff_peak - float(current_equity)) / eff_peak) if eff_peak > 0 else 0.0
    cur_dd = max(0.0, cur_dd)

    vols: Dict[str, Optional[float]] = {}
    for sym in symbols:
        s = close_series_map[sym]
        if s is not None and len(s) >= vol_lookback_bars + 1:
            rets = s.pct_change().dropna().iloc[-vol_lookback_bars:]
            std = float(rets.std(ddof=1)) if len(rets) > 1 else np.nan
            ann_vol = std * np.sqrt(BARS_PER_YEAR_8H) if np.isfinite(std) else None
            vols[sym] = ann_vol
        else:
            vols[sym] = None

    if sizing_mode == "equal_weight":
        w_eq = min(max_gross_leverage / n, max_asset_weight)
        raw_w = {sym: w_eq for sym in symbols}
    else:
        valid_syms = [sym for sym in symbols if vols[sym] is not None and vols[sym] > 0.05]
        if not valid_syms:
            raw_w = {sym: 1.0 / n for sym in symbols}
        else:
            n_valid = len(valid_syms)
            raw_w = {}
            for sym in symbols:
                v = vols[sym]
                if v is not None and v > 0.05:
                    w = (target_annual_vol / n_valid) / max(v, 0.05)
                    raw_w[sym] = min(w, max_asset_weight)
                else:
                    # Fallback for symbols still warming up volatility window
                    raw_w[sym] = min(1.0 / n, max_asset_weight)
            gross = sum(raw_w.values())
            if gross > max_gross_leverage and gross > 0:
                factor = max_gross_leverage / gross
                raw_w = {sym: w * factor for sym, w in raw_w.items()}

    scale = 1.0
    if sizing_mode == "vol_target_dd":
        if cur_dd >= dd_scale_2:
            scale = 0.25
        elif cur_dd >= dd_scale_1:
            scale = 0.50

    final_w = {sym: w * scale for sym, w in raw_w.items()}
    return WeightResult(
        weights=final_w,
        volatilities=vols,
        drawdown_pct=cur_dd,
        dd_scale=scale,
        gross_weight=sum(final_w.values()),
    )


def _floor_to_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        return value
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


def _ceil_to_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        return value
    return (value / step).to_integral_value(rounding=ROUND_UP) * step


def quantize_quantity(
    notional_usd: Decimal,
    price: Decimal,
    step_size: Decimal,
    min_notional: Decimal = Decimal("5"),
    min_qty: Decimal = Decimal("0"),
) -> Tuple[Decimal, Optional[str]]:
    """
    Converts desired USD notional into an exchange-valid contract quantity rounded
    DOWN to Binance stepSize, validating minQty and minNotional.
    Returns (qty, skip_reason_or_None).
    """
    if price <= 0 or notional_usd <= 0:
        return Decimal("0"), "invalid_price_or_notional"

    raw_qty = notional_usd / price
    qty = _floor_to_step(raw_qty, step_size)
    if qty <= 0 or qty < min_qty:
        return Decimal("0"), f"qty_below_min_qty(qty={qty},min_qty={min_qty})"

    actual_notional = qty * price
    if actual_notional < min_notional:
        return (
            Decimal("0"),
            f"below_min_notional(notional={actual_notional:.2f}<min={min_notional:.2f})",
        )
    return qty.normalize(), None


def quantize_stop_price(
    entry_price: Decimal,
    atr: Decimal,
    side: int,
    sl_atr_mult: Decimal = Decimal("3.5"),
    tick_size: Decimal = Decimal("0.01"),
) -> Decimal:
    """
    Computes exact STOP_MARKET trigger price rounded to Binance tickSize:
      - Long (+1): entry_price - sl_atr_mult * ATR (rounded DOWN to tick_size)
      - Short (-1): entry_price + sl_atr_mult * ATR (rounded UP to tick_size)
    """
    dist = sl_atr_mult * atr
    if side == 1:
        raw = max(tick_size, entry_price - dist)
        px = _floor_to_step(raw, tick_size)
    else:
        raw = entry_price + dist
        px = _ceil_to_step(raw, tick_size)
    return px.normalize()
