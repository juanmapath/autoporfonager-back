"""05a B1-H2: simulador del backtest de ranking (paridad con el engine del vivo, calendario, órdenes, margen)."""
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from apps.instruments.models import Instrument
from apps.strategies.engines.ranked_allocation import RankedAllocationEngine
from apps.strategies.leverage.simulator import SimCosts
from apps.strategies.ranking_backtest.data import ADJ, align_to_calendar, rebalance_flags, splice
from apps.strategies.ranking_backtest.simulator import RankingSimulator, check_causal
from apps.strategies.signals.catalog import STRATEGY_MAP
from core.market_time import is_last_business_day

GOLD = {"mode": "strategy", "strategy_name": "TrendFollowing_GoldCross", "params": {"short_ma": 10, "long_ma": 30}}


def _bars(n=420, seeds=(1, 2, 3), late=None, start="2021-01-04"):
    """Barras sintéticas con tendencias alternas; `late={sym: k}` hace que el activo empiece en el día k."""
    idx = pd.bdate_range(start, periods=n)
    out = {}
    for j, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        phase = np.sin(np.arange(n) / (40 + 9 * j)) * 0.004
        close = 100 * np.exp(np.cumsum(phase + rng.normal(0.0003 * j, 0.012, n)))
        df = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                           "Volume": 1000.0, ADJ: close * (1 + 0.0001 * np.arange(n))}, index=idx)
        sym = "ABC"[j] * 3
        k = (late or {}).get(sym, 0)
        out[sym] = df.iloc[k:]
    return out, idx


PARAMS = {
    "metrics": [{"key": "momentum_6m", "weight": 1.0}, {"key": "volatility_3m", "weight": 0.5}],
    "rank_weights": [0.5, 0.3, 0.2],
}


# --------------------------------------------------------------------------- calendario
@pytest.mark.parametrize("freq", ["daily", "weekly", "monthly", "quarterly", "quarterly_earnings"])
def test_rebalance_flags_match_is_last_business_day(freq):
    # ventanas alrededor de cierres de periodo con feriados (Navidad/Año Nuevo, Viernes Santo = fin de
    # marzo 2024 el jueves 28, Memorial Day, fin de agosto, Acción de Gracias)
    windows = [("2023-12-20", "2024-01-05"), ("2024-02-22", "2024-03-05"), ("2024-03-25", "2024-04-03"),
               ("2024-05-24", "2024-06-04"), ("2024-08-26", "2024-09-04"), ("2024-11-25", "2024-12-03")]
    idx = pd.DatetimeIndex(sorted(set().union(*[set(pd.bdate_range(a, b)) for a, b in windows])))
    flags = rebalance_flags(idx, freq)
    expected = [is_last_business_day(d.date(), frequency=freq) for d in idx]
    assert list(flags) == expected


def test_rebalance_flags_never():
    assert not rebalance_flags(pd.bdate_range("2024-01-01", periods=40), "never").any()


def test_align_seven_day_asset_to_nyse_calendar():
    days = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    btc = pd.DataFrame({c: np.arange(len(days), dtype=float) + 1 for c in ("Open", "High", "Low", "Close", ADJ)},
                       index=days)
    btc["Volume"] = 1.0
    cal = pd.bdate_range("2024-01-02", "2024-03-29")
    out = align_to_calendar(btc, cal)
    assert len(out) == len(cal) and not out["Close"].isna().any()
    assert out.loc["2024-01-05", "Close"] == btc.loc["2024-01-05", "Close"]


def test_align_excludes_dates_before_first_bar():
    cal = pd.bdate_range("2024-01-01", periods=30)
    df = pd.DataFrame({c: 1.0 for c in ("Open", "High", "Low", "Close", ADJ, "Volume")}, index=cal[10:])
    assert align_to_calendar(df, cal).index[0] == cal[10]


def test_splice_scales_proxy_to_first_close():
    idx = pd.bdate_range("2024-01-01", periods=20)
    proxy = pd.DataFrame({c: np.linspace(10, 20, 20) for c in ("Open", "High", "Low", "Close", ADJ)}, index=idx)
    proxy["Volume"] = 5.0
    main = proxy.iloc[10:] * 3
    out, at = splice(main, proxy)
    assert at == idx[10] and len(out) == 20
    assert np.allclose(out["Close"].iloc[:10].values, proxy["Close"].iloc[:10].values * 3)


# --------------------------------------------------------------------------- paridad
@pytest.mark.django_db
@pytest.mark.parametrize("execution", [{"mode": "hold"}, GOLD])
def test_daily_parity_with_live_engine(execution):
    """Las exposiciones del simulador en cada t son las que da compute_signal del vivo (base de datos,
    sub-estrategia calculada sobre las barras hasta t) con el mismo ranking congelado."""
    bars, idx = _bars(late={"CCC": 150})
    for s in bars:
        Instrument.objects.create(symbol=s, name=s, asset_class="equity")
    params = {**PARAMS, "execution": execution}
    sim = RankingSimulator(bars, params, start=idx[130], frequency="monthly", min_history=130,
                           record_targets=True, costs=SimCosts(margin_spread=0.0))
    res = sim.run()

    engine = RankedAllocationEngine()
    last = None
    for i, t in enumerate(sim.index):
        uni = [s for s, df in bars.items() if (df.index <= t).sum() >= 130]
        ohlcv = {s: bars[s][bars[s].index <= t] for s in uni}
        prm = {**params, "_as_of": t.date(), "_partial_universe": "cash"}
        if not (sim.flags[i] or last is None or set(last) != set(uni)):
            prm["frozen_ranking"] = last
        targets, diag = engine.compute_signal(ohlcv, prm, {})
        last = sorted(diag, key=lambda s: diag[s]["rank"])
        assert res.targets[i] == targets, f"día {t.date()}"
    if execution["mode"] == "strategy":
        assert any(any(v > 0 for v in d.values()) for d in res.targets)
        assert any(all(v == 0 for v in d.values()) for d in res.targets if d)


def test_ranking_only_recomputed_on_rebalance_or_universe_change():
    bars, idx = _bars(late={"CCC": 200})
    sim = RankingSimulator(bars, {**PARAMS, "execution": {"mode": "hold"}}, start=idx[130], min_history=130)
    res = sim.run()
    flag_days = {str(d.date()) for d, f in zip(sim.index, sim.flags) if f}
    entry_day = res.universe_entries["CCC"]
    for r in res.rankings[1:]:
        assert r["date"] in flag_days or r["date"] == entry_day
    assert len(res.rankings) >= 5


def test_late_asset_enters_after_min_history():
    bars, idx = _bars(late={"CCC": 200})
    res = RankingSimulator(bars, {**PARAMS, "execution": {"mode": "hold"}}, start=idx[130], min_history=130).run()
    assert res.universe_entries["CCC"] == str(bars["CCC"].index[129].date())
    before = res.weights.loc[res.weights.index < pd.Timestamp(res.universe_entries["CCC"]), "CCC"]
    assert (before == 0).all()


def test_partial_universe_leaves_missing_rank_weight_in_cash():
    bars, idx = _bars(late={"CCC": 300})
    res = RankingSimulator(bars, {**PARAMS, "execution": {"mode": "hold"}}, start=idx[130], min_history=130,
                           costs=SimCosts(slippage=0.0, margin_spread=0.0)).run()
    first = res.weights.iloc[0]
    assert first["CCC"] == 0 and abs(first.sum() - 0.8) < 1e-9  # pesos 0.5 + 0.3; el 0.2 en caja


# --------------------------------------------------------------------------- órdenes
def test_trades_follow_live_rebalance_rules():
    bars, idx = _bars()
    sim = RankingSimulator(bars, {**PARAMS, "execution": GOLD}, start=idx[130], min_history=130,
                           frequency="monthly", tolerance=0.05)
    res = sim.run()
    flag_days = {str(d.date()) for d, f in zip(sim.index, sim.flags) if f}
    reasons = {t["reason"] for t in res.trades}
    assert reasons <= {"signal_entry", "signal_exit", "bot_rebalance"}
    assert {"signal_entry", "signal_exit"} <= reasons
    assert all(t["date"] in flag_days for t in res.trades if t["reason"] == "bot_rebalance")


def test_huge_tolerance_only_entries_and_exits():
    bars, idx = _bars()
    res = RankingSimulator(bars, {**PARAMS, "execution": {"mode": "hold"}}, start=idx[130], min_history=130,
                           tolerance=10.0).run()
    assert {t["reason"] for t in res.trades} == {"signal_entry"}


def test_single_asset_hold_tracks_adjusted_close():
    bars, idx = _bars(seeds=(5,))
    res = RankingSimulator(bars, {"metrics": [], "rank_weights": [1.0], "execution": {"mode": "hold"}},
                           start=idx[0], min_history=1, costs=SimCosts(slippage=0.0, margin_spread=0.0)).run()
    adj = bars["AAA"][ADJ].values
    assert np.allclose(res.equity / res.equity[0], adj / adj[0])
    assert res.interest_paid == 0.0


# --------------------------------------------------------------------------- margen y caja
def test_margin_interest_only_when_levered():
    bars, idx = _bars(seeds=(5,))
    base = {"metrics": [], "rank_weights": [1.0], "execution": {"mode": "hold"}}
    rates = pd.Series(5.0, index=idx)
    c = SimCosts(slippage=0.0)  # con slippage la compra a 1x deja la caja apenas negativa
    r1 = RankingSimulator(bars, base, start=idx[0], min_history=1, rates=rates, costs=c).run()
    r2 = RankingSimulator(bars, {**base, "leverage": 2.0}, start=idx[0], min_history=1, rates=rates, costs=c).run()
    assert r1.interest_paid == 0.0
    assert r2.interest_paid > 0 and abs(r2.exposure[0] - 2.0) < 0.01


def test_cash_yield_on_free_cash():
    bars, idx = _bars(late={"CCC": 300})
    rates = pd.Series(5.0, index=idx)
    kw = dict(start=idx[130], min_history=130, rates=rates)
    p = {**PARAMS, "execution": {"mode": "hold"}}
    off = RankingSimulator(bars, p, **kw).run()
    on = RankingSimulator(bars, p, costs=SimCosts(cash_yield=True), **kw).run()
    assert off.cash_yield_earned == 0 and on.cash_yield_earned > 0
    assert on.equity[-1] > off.equity[-1]


def test_margin_call_liquidates_and_waits_for_rebalance():
    idx = pd.bdate_range("2024-01-02", periods=60)
    close = np.r_[np.full(10, 100.0), np.full(50, 75.0)]  # caída de 25% con 3x: equity/exposición ≈ 0.11 < 0.30
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, ADJ: close, "Volume": 1.0},
                      index=idx)
    sim = RankingSimulator({"AAA": df}, {"metrics": [], "rank_weights": [1.0], "leverage": 3.0,
                                         "execution": {"mode": "hold"}}, start=idx[0], min_history=1)
    res = sim.run()
    assert res.margin_calls == [str(idx[10].date())]
    reentry = [t for t in res.trades if t["side"] == "buy" and t["date"] > res.margin_calls[0]]
    first_flag = next(str(d.date()) for d, f in zip(sim.index, sim.flags) if f and d > idx[10])
    assert reentry and reentry[0]["date"] == first_flag


# --------------------------------------------------------------------------- validaciones
def test_fundamental_metric_rejected():
    bars, idx = _bars()
    with pytest.raises(ValueError, match="per"):
        RankingSimulator(bars, {"metrics": [{"key": "per", "weight": 1}], "execution": {"mode": "hold"}},
                         start=idx[0])


def test_layered_policy_rejected():
    bars, idx = _bars()
    with pytest.raises(ValueError, match="layered"):
        RankingSimulator(bars, {**PARAMS, "execution": {"mode": "hold"}, "leverage": 1.0, "max_leverage": 2.0,
                                "leverage_policy": {"type": "layered", "scalers": [{"key": "vol_target"}]}},
                         start=idx[0])


def test_causality_check_and_daily_fallback():
    bars, idx = _bars()
    fn = STRATEGY_MAP["TrendFollowing_GoldCross"]
    assert check_causal(fn, bars["AAA"], GOLD["params"])

    def peeking(df, params):  # usa el cierre de mañana: no causal
        s = (df["Close"].shift(-1) > df["Close"]).astype(int).replace(0, -1)
        return s, pd.DataFrame(index=df.index)

    assert not check_causal(peeking, bars["AAA"], {})
    p = {**PARAMS, "execution": GOLD}
    pre = RankingSimulator(bars, p, start=idx[130], min_history=130).run()
    daily = RankingSimulator(bars, p, start=idx[130], min_history=130, force_daily_sub_signals=True).run()
    assert daily.warnings and not pre.warnings
    assert np.allclose(pre.equity, daily.equity)


# H3: toda estrategia del catálogo que pueda usar un bot de ranking como ejecución debe ser causal
# (la señal en t no cambia al ver barras posteriores); si no, el simulador recalcula día a día.
@pytest.mark.parametrize("name", sorted(STRATEGY_MAP))
def test_catalog_strategies_are_causal(name):
    bars, _ = _bars(n=600, seeds=(5,))
    assert check_causal(STRATEGY_MAP[name], bars["AAA"], {}, probes=10)
