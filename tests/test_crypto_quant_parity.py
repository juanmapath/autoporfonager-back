"""
Mathematical parity (< 1e-6) and unit tests for apps.crypto_perps.quant against
the reference research engine in base-docs/crypto/.
"""
import importlib.util
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apps.crypto_perps.quant import (
    TF_210_ATRSL_PARAMS,
    build_tf_signals,
    compute_portfolio_weights,
    evaluate_latest_signal,
    evaluate_smart_cold_start,
    quantize_quantity,
    quantize_stop_price,
)


def _load_reference_modules():
    base_dir = Path(__file__).resolve().parents[2] / "base-docs" / "crypto"
    assert (base_dir / "realistic_engine.py").exists(), f"Missing {base_dir}"

    import sys
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    spec_s = importlib.util.spec_from_file_location("ref_strategies", base_dir / "strategies.py")
    ref_strategies = importlib.util.module_from_spec(spec_s)
    spec_s.loader.exec_module(ref_strategies)
    return ref_strategies


def _synthetic_ohlc(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.001, 0.025, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.02, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.02, size=n))
    vol = rng.uniform(1e6, 5e7, size=n)
    dates = pd.date_range("2025-01-01", periods=n, freq="8h", tz="UTC")
    return pd.DataFrame({
        "Date": dates,
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": vol,
    })


def test_exact_indicator_and_signal_parity_vs_reference():
    ref_strategies = _load_reference_modules()
    raw = _synthetic_ohlc(500, seed=123)

    ref_df = ref_strategies.build_tf_signals(
        raw,
        dema1=TF_210_ATRSL_PARAMS["dema1"],
        dema2=TF_210_ATRSL_PARAMS["dema2"],
        zscore_period=TF_210_ATRSL_PARAMS["zscore_period"],
        smaz=TF_210_ATRSL_PARAMS["smaz"],
        z_threshold=TF_210_ATRSL_PARAMS["z_threshold"],
    )
    prod_df = build_tf_signals(raw)

    assert len(prod_df) == len(ref_df)
    for col in ("DEMA1", "DEMA2", "zscore", "zDEMA", "zdema_slope", "ATR"):
        max_diff = np.max(np.abs(prod_df[col].values - ref_df[col].values))
        assert max_diff < 1e-10, f"Parity breach in {col}: max_diff={max_diff}"

    for col in ("cond_signal_long", "cond_signal_short", "cond_out_long", "cond_out_short"):
        assert np.array_equal(prod_df[col].values, ref_df[col].values), f"Signal mismatch in {col}"


def test_smart_cold_start_rules():
    raw = _synthetic_ohlc(450, seed=7)
    snap = evaluate_latest_signal(raw)
    assert snap is not None
    assert snap.bars_count == 450

    # Fresh signal (age=1) always allowed
    snap.active_side = 1
    snap.signal_age_bars = 1
    snap.extension_atr = 3.5
    snap.momentum_accelerating = False
    ok, _ = evaluate_smart_cold_start(snap, max_age_bars=15, max_ext_atr=2.0)
    assert ok is True

    # Young & unextended allowed
    snap.signal_age_bars = 8
    snap.extension_atr = 1.2
    snap.momentum_accelerating = False
    ok, _ = evaluate_smart_cold_start(snap, max_age_bars=15, max_ext_atr=2.0)
    assert ok is True

    # Young & accelerating allowed even if slightly extended
    snap.signal_age_bars = 10
    snap.extension_atr = 2.4
    snap.momentum_accelerating = True
    ok, _ = evaluate_smart_cold_start(snap, max_age_bars=15, max_ext_atr=2.0)
    assert ok is True

    # Mature (> 15 bars) blocked
    snap.signal_age_bars = 20
    snap.extension_atr = 0.5
    snap.momentum_accelerating = True
    ok, reason = evaluate_smart_cold_start(snap, max_age_bars=15, max_ext_atr=2.0)
    assert ok is False
    assert "cold_start_blocked" in reason

    # Overextended (> 2.0 ATR) and not accelerating blocked
    snap.signal_age_bars = 8
    snap.extension_atr = 2.8
    snap.momentum_accelerating = False
    ok, _ = evaluate_smart_cold_start(snap, max_age_bars=15, max_ext_atr=2.0)
    assert ok is False


def test_portfolio_sizing_modes():
    s_low_vol = pd.Series(100.0 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.005, 120))))
    s_high_vol = pd.Series(100.0 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.04, 120))))
    series_map = {"LOW": s_low_vol, "HIGH": s_high_vol}

    # equal_weight 1.0x
    eq_res = compute_portfolio_weights(
        series_map, sizing_mode="equal_weight", max_gross_leverage=1.0, max_asset_weight=0.50
    )
    assert pytest.approx(eq_res.weights["LOW"], rel=1e-6) == 0.5
    assert pytest.approx(eq_res.weights["HIGH"], rel=1e-6) == 0.5
    assert eq_res.dd_scale == 1.0

    # equal_weight 1.5x leveraged
    eq_lev = compute_portfolio_weights(
        series_map, sizing_mode="equal_weight", max_gross_leverage=1.5, max_asset_weight=0.80
    )
    assert pytest.approx(eq_lev.gross_weight, rel=1e-6) == 1.5

    # vol_target 2.00x (90% vol preset)
    vt90 = compute_portfolio_weights(
        series_map, sizing_mode="vol_target", target_annual_vol=0.90, max_asset_weight=0.40, max_gross_leverage=2.00
    )
    assert vt90.weights["LOW"] <= 0.40 + 1e-9
    assert vt90.gross_weight <= 2.00 + 1e-9

    # vol_target: low-vol asset gets higher weight than high-vol asset, capped at max_asset_weight
    vt_res = compute_portfolio_weights(
        series_map,
        sizing_mode="vol_target",
        target_annual_vol=0.45,
        max_asset_weight=0.30,
        max_gross_leverage=1.25,
    )
    assert vt_res.weights["LOW"] > vt_res.weights["HIGH"]
    assert vt_res.weights["LOW"] <= 0.30 + 1e-9
    assert vt_res.gross_weight <= 1.25 + 1e-9

    # vol_target_dd at -18% drawdown -> 0.50x scale
    dd1_res = compute_portfolio_weights(
        series_map,
        sizing_mode="vol_target_dd",
        current_equity=820.0,
        peak_equity=1000.0,
    )
    assert dd1_res.dd_scale == 0.50
    assert pytest.approx(dd1_res.weights["HIGH"], rel=1e-6) == vt_res.weights["HIGH"] * 0.50

    # vol_target_dd at -26% drawdown -> 0.25x scale
    dd2_res = compute_portfolio_weights(
        series_map,
        sizing_mode="vol_target_dd",
        current_equity=740.0,
        peak_equity=1000.0,
    )
    assert dd2_res.dd_scale == 0.25
    assert pytest.approx(dd2_res.weights["HIGH"], rel=1e-6) == vt_res.weights["HIGH"] * 0.25


def test_exchange_quantization():
    # ETHUSDT: stepSize=0.001, minNotional=20
    qty, reason = quantize_quantity(
        notional_usd=Decimal("100"),
        price=Decimal("3250.50"),
        step_size=Decimal("0.001"),
        min_notional=Decimal("20"),
    )
    assert reason is None
    assert qty == Decimal("0.03")  # floor(100/3250.50 = 0.03076...) to 0.001 -> 0.030

    # Below minNotional rejected cleanly
    qty_low, reason_low = quantize_quantity(
        notional_usd=Decimal("15"),
        price=Decimal("3250.50"),
        step_size=Decimal("0.001"),
        min_notional=Decimal("20"),
    )
    assert qty_low == Decimal("0")
    assert reason_low is not None and "below_min_notional" in reason_low

    # Stop price quantization: Long rounds DOWN, Short rounds UP
    sl_long = quantize_stop_price(
        entry_price=Decimal("100.00"),
        atr=Decimal("2.13"),
        side=1,
        sl_atr_mult=Decimal("3.5"),
        tick_size=Decimal("0.01"),
    )
    # 100 - 7.455 = 92.545 -> floor to 0.01 = 92.54
    assert sl_long == Decimal("92.54")

    sl_short = quantize_stop_price(
        entry_price=Decimal("100.00"),
        atr=Decimal("2.13"),
        side=-1,
        sl_atr_mult=Decimal("3.5"),
        tick_size=Decimal("0.01"),
    )
    # 100 + 7.455 = 107.455 -> ceil to 0.01 = 107.46
    assert sl_short == Decimal("107.46")
