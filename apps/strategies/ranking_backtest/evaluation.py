"""
Evaluación del backtest de ranking (05a §5): variantes sobre las mismas barras, métricas por periodo,
validez del ranking (IC de Spearman y retorno por puesto), diversificación y salida para BacktestRun.
"""
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from apps.strategies.leverage import metrics as M
from apps.strategies.leverage.simulator import SimCosts
from apps.strategies.leverage.study import crisis_windows
from apps.strategies.ranking_backtest.data import ADJ, align_to_calendar, download_bars, load_universe, rate_series
from apps.strategies.ranking_backtest.simulator import DEFAULT_MIN_HISTORY, RankingBacktestResult, RankingSimulator
from apps.strategies.signals.sizing import resolve_leverage_policy

BENCHMARKS = ("QQQ", "SPY")
DEFAULT_FREQUENCY = "monthly"   # 05a §9.3: si el bot hereda y no se indica portafolio
INHERIT = (None, "", "inherit")


# ------------------------------------------------------------------------------------------ spec
@dataclass
class BacktestSpec:
    """Lo que hace falta para simular un bot de ranking, venga de la base o de un YAML."""
    name: str
    symbols: List[str]
    params: Dict[str, Any]
    frequency: str = DEFAULT_FREQUENCY
    tolerance: float = 0.0
    tolerance_mode: str = "relative"
    proxies: Dict[str, str] = field(default_factory=dict)
    version: Any = None
    note: str = ""


def _rebalance_from(params: Dict[str, Any], portfolio=None):
    freq, tol, mode = params.get("rebalance_frequency"), params.get("rebalance_tolerance"), \
        params.get("rebalance_tolerance_mode")
    if freq in INHERIT:
        freq = portfolio.rebalance_frequency if portfolio is not None else DEFAULT_FREQUENCY
    if tol in INHERIT:
        tol = float(portfolio.rebalance_tolerance) if portfolio is not None else 0.0
    if mode in INHERIT:
        mode = portfolio.rebalance_tolerance_mode if portfolio is not None else "relative"
    return str(freq), float(tol), str(mode)


def spec_from_version(version, portfolio=None, proxies: Optional[Dict[str, str]] = None) -> BacktestSpec:
    params = dict(version.params or {})
    symbols = [si.instrument.symbol for si in version.instruments.select_related("instrument").all()
               if getattr(si, "role", "traded") == "traded"]
    if not symbols:
        raise ValueError(f"La versión {version.id} no tiene instrumentos.")
    freq, tol, mode = _rebalance_from(params, portfolio)
    return BacktestSpec(name=f"{version.strategy.name} v{version.version}", symbols=symbols, params=params,
                        frequency=freq, tolerance=tol, tolerance_mode=mode, proxies=dict(proxies or {}),
                        version=version)


def specs_from_yaml(path) -> List[BacktestSpec]:
    """YAML: name, symbols, proxies, rebalance {frequency, tolerance, mode}, params (base) y opcionalmente
    `variants: [{name, params, note}]` (cada `params` se mezcla sobre la base). Una spec por variante."""
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    base = dict(raw.get("params") or {})
    reb = raw.get("rebalance") or {}
    common = dict(symbols=[str(s).upper() for s in raw["symbols"]],
                  frequency=str(reb.get("frequency", DEFAULT_FREQUENCY)),
                  tolerance=float(reb.get("tolerance", 0.0)), tolerance_mode=str(reb.get("mode", "relative")),
                  proxies={str(k).upper(): str(v) for k, v in (raw.get("proxies") or {}).items()})
    variants = raw.get("variants") or [{"name": raw.get("name", Path(path).stem), "params": {}}]
    out = []
    for v in variants:
        params = copy.deepcopy(base)
        params.update(copy.deepcopy(v.get("params") or {}))
        out.append(BacktestSpec(name=str(v["name"]), params=params, note=str(v.get("note", "")), **common))
    return out


# ------------------------------------------------------------------------------------------ métricas
def _rebase(s: pd.Series, a=None, b=None) -> pd.Series:
    seg = s
    if a is not None:
        seg = seg[seg.index >= pd.Timestamp(a)]
    if b is not None:
        seg = seg[seg.index < pd.Timestamp(b)]
    return seg / float(seg.iloc[0]) if len(seg) and float(seg.iloc[0]) > 0 else seg


def period_metrics(equity: pd.Series) -> Dict[str, Any]:
    if equity is None or len(equity) < 3:
        return {"cagr": None, "max_dd": None, "calmar": None, "sortino": None, "sharpe": None, "vol": None}
    s = M.summary(equity)
    r = equity.pct_change().dropna()
    return {"cagr": s["cagr"], "max_dd": s["max_dd"], "calmar": s["calmar"], "sortino": s["sortino"],
            "sharpe": s["sharpe"], "vol": float(r.std() * np.sqrt(252)) if len(r) > 1 else None}


def metrics_by_period(equity: pd.Series, split, crises: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {"full": period_metrics(_rebase(equity)),
           "half_a": period_metrics(_rebase(equity, b=split)),
           "half_b": period_metrics(_rebase(equity, a=split))}
    out["crises"] = [{"name": w["name"], "dd": M.window_drawdown(equity, w["start"], w["end"])} for w in crises]
    return out


def capital_usage(res: RankingBacktestResult) -> Dict[str, Any]:
    eq = res.equity
    ok = eq > 0
    # costes por año sobre la equity media (en % del capital inicial se inflan cuando la cartera crece)
    years = max(len(eq) / 252.0, 1e-9)
    base = float(np.mean(eq)) * years if len(eq) and np.mean(eq) > 0 else 1.0
    return {
        "time_invested": float(np.mean(res.exposure > 1e-3)) if len(eq) else 0.0,
        "avg_exposure": float(np.mean(res.exposure)) if len(eq) else 0.0,
        "avg_cash": float(np.mean(res.cash[ok] / eq[ok])) if ok.any() else 0.0,
        "turnover": res.turnover,
        "interest_paid_pct": res.interest_paid / base,
        "slippage_pct": (res.slippage_paid + res.commission_paid) / base,
        "cash_yield_pct": res.cash_yield_earned / base,
        "margin_calls": len(res.margin_calls),
        "trades": len(res.trades),
    }


def _spearman(a: pd.Series, b: pd.Series) -> Optional[float]:
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 3:
        return None
    x, y = df.iloc[:, 0].rank(), df.iloc[:, 1].rank()
    if x.std() == 0 or y.std() == 0:
        return None
    return float(x.corr(y))


def _forward_returns(bars: Dict[str, pd.DataFrame], a: pd.Timestamp, b: pd.Timestamp, symbols) -> pd.Series:
    out = {}
    for s in symbols:
        adj = bars[s][ADJ]
        if a in adj.index and b in adj.index and adj[a] > 0:
            out[s] = float(adj[b] / adj[a] - 1)
    return pd.Series(out, dtype=float)


def ranking_validity(res: RankingBacktestResult, bars: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """IC de Spearman entre el score de cada re-ranking y el retorno hasta el siguiente, y retorno anualizado
    por puesto (1.º … N.º) componiendo los periodos en que ese puesto existía."""
    rk = res.rankings
    ics, by_rank = [], {}
    pos = {d: i for i, d in enumerate(res.dates)}
    for cur, nxt in zip(rk[:-1], rk[1:]):
        a, b = pd.Timestamp(cur["date"]), pd.Timestamp(nxt["date"])
        fwd = _forward_returns(bars, a, b, cur["order"])
        scores = pd.Series({s: v for s, v in cur["scores"].items() if v is not None}, dtype=float)
        ic = _spearman(scores, fwd)
        if ic is not None:
            ics.append({"date": cur["date"], "ic": ic, "n": int(len(scores))})
        days = pos[b] - pos[a]
        for p, s in enumerate(cur["order"]):
            if s in fwd.index:
                acc = by_rank.setdefault(p + 1, {"growth": 1.0, "days": 0, "periods": 0})
                acc["growth"] *= 1 + fwd[s]
                acc["days"] += days
                acc["periods"] += 1
    vals = np.array([x["ic"] for x in ics], dtype=float)
    n = len(vals)
    sd = float(vals.std(ddof=1)) if n > 1 else None
    stats = {"mean": float(vals.mean()) if n else None, "std": sd,
             "pct_positive": float((vals > 0).mean()) if n else None,
             "t": float(vals.mean() / (sd / np.sqrt(n))) if n > 1 and sd and sd > 0 else None, "n": n}
    per_rank = []
    for p in sorted(by_rank):
        acc = by_rank[p]
        ann = acc["growth"] ** (252.0 / acc["days"]) - 1 if acc["days"] > 0 and acc["growth"] > 0 else None
        per_rank.append({"rank": p, "annual_return": float(ann) if ann is not None else None,
                         "periods": acc["periods"]})
    spread = (per_rank[0]["annual_return"] - per_rank[-1]["annual_return"]) \
        if len(per_rank) > 1 and per_rank[0]["annual_return"] is not None and per_rank[-1]["annual_return"] is not None \
        else None
    return {"ic": ics, "ic_stats": stats, "per_rank": per_rank, "top_minus_bottom": spread}


def correlation(a: pd.Series, b: Optional[pd.Series]) -> Optional[float]:
    if b is None or a is None:
        return None
    df = pd.concat([a.pct_change(), b.pct_change()], axis=1).dropna()
    if len(df) < 20:
        return None
    return float(df.iloc[:, 0].corr(df.iloc[:, 1]))


def percentile_of(value: Optional[float], dist: List[Optional[float]]) -> Optional[float]:
    d = [x for x in dist if x is not None and np.isfinite(x)]
    if value is None or not d:
        return None
    # empates (p. ej. pesos iguales: todo orden da lo mismo) cuentan como mitad
    tie = [abs(x - value) <= 1e-9 * max(1.0, abs(value)) for x in d]
    below = [x < value and not t for x, t in zip(d, tie)]
    return float((np.mean(below) + 0.5 * np.mean(tie)) * 100.0)


# ------------------------------------------------------------------------------------------ variantes
def equal_weights_params(params: Dict[str, Any], n_symbols: int) -> Dict[str, Any]:
    """Pesos iguales con la misma exposición total que los pesos por puesto del bot."""
    p = copy.deepcopy(params)
    rw = [float(w) for w in (params.get("rank_weights") or [])]
    n = len(rw) or n_symbols
    total = sum(rw) if rw else 1.0
    p["rank_weights"] = [total / n] * n
    return p


def inverted_params(params: Dict[str, Any], n_symbols: int) -> Dict[str, Any]:
    p = copy.deepcopy(params)
    rw = list(params.get("rank_weights") or [1.0 / n_symbols] * n_symbols)
    p["rank_weights"] = rw[::-1]
    return p


def hold_params(params: Dict[str, Any]) -> Dict[str, Any]:
    p = copy.deepcopy(params)
    p["execution"] = {"mode": "hold"}
    return p


def random_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """El orden lo da `ranking_override`; las métricas no se usan, así que no se calculan."""
    p = copy.deepcopy(params)
    p["metrics"] = []
    return p


class RandomOrder:
    """Permutación aleatoria del universo en cada re-ranking; reproducible con la semilla."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def __call__(self, t, universe: List[str]) -> List[str]:
        return [universe[i] for i in self.rng.permutation(len(universe))]


# ------------------------------------------------------------------------------------------ estudio
@dataclass
class StudyData:
    bars: Dict[str, pd.DataFrame]
    calendar: pd.DatetimeIndex
    splices: List[Dict[str, str]]
    benchmarks: Dict[str, pd.Series]
    rates: Optional[pd.Series] = None
    regime_series: Optional[Dict[str, pd.Series]] = None


def load_study_data(spec: BacktestSpec, start: str, end: Optional[str], history_start: Optional[str] = None,
                    with_rates: bool = True) -> StudyData:
    hs = history_start or (pd.Timestamp(start) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
    bars, cal, splices = load_universe(spec.symbols, hs, end, spec.proxies)
    benches = {}
    for b in BENCHMARKS:
        df = bars[b] if b in bars else align_to_calendar(download_bars(b, hs, end), cal)
        if not df.empty:
            benches[b] = df[ADJ]
    rates = rate_series(hs, end) if with_rates else None
    regimes = None
    policy = resolve_leverage_policy(spec.params)
    if policy.uses_regimes:
        from apps.strategies.regimes.service import fetch_series_backtest

        regimes = fetch_series_backtest(policy, hs, end)
    return StudyData(bars, cal, splices, benches, rates, regimes)


class RankingStudy:
    def __init__(self, spec: BacktestSpec, data: StudyData, *, start, end=None, split="2017-01-01",
                 min_history: int = DEFAULT_MIN_HISTORY, costs: Optional[SimCosts] = None,
                 random_runs: int = 200, seed: int = 7, portfolio_series: Optional[pd.Series] = None,
                 initial_cash: float = 100000.0, workers: int = 1):
        self.workers = max(1, int(workers))
        self.spec, self.data = spec, data
        self.start, self.end = pd.Timestamp(start), (pd.Timestamp(end) if end else None)
        self.split = pd.Timestamp(split)
        self.min_history, self.costs = min_history, costs or SimCosts()
        self.random_runs, self.seed = int(random_runs), int(seed)
        self.portfolio_series = portfolio_series
        self.initial_cash = initial_cash

    def _sim_kwargs(self, **kw) -> Dict[str, Any]:
        return dict(start=self.start, end=self.end, frequency=self.spec.frequency,
                    tolerance=self.spec.tolerance, tolerance_mode=self.spec.tolerance_mode, costs=self.costs,
                    initial_cash=self.initial_cash, min_history=self.min_history, rates=self.data.rates,
                    regime_series=self.data.regime_series, calendar=self.data.calendar, **kw)

    def _sim(self, params, **kw) -> RankingBacktestResult:
        return RankingSimulator(self.data.bars, params, **self._sim_kwargs(**kw)).run()

    def run(self, progress=None) -> Dict[str, Any]:
        from apps.strategies.ranking_backtest.parallel import run_random

        sp, n = self.spec.params, len(self.spec.symbols)
        log = progress or (lambda msg: None)
        runs: Dict[str, RankingBacktestResult] = {}
        log("bot")
        bot_sim = RankingSimulator(self.data.bars, sp, **self._sim_kwargs())
        runs["bot"] = bot_sim.run()
        # la sub-estrategia (si la hay y es causal) se calcula una vez y se reutiliza en las variantes
        pre = {"precomputed_sub": bot_sim.sub_pre} if bot_sim.sub_pre else {}
        log("pesos iguales")
        runs["equal"] = self._sim(equal_weights_params(sp, n), **pre)
        log("ranking invertido")
        runs["inverted"] = self._sim(inverted_params(sp, n), **pre)
        if (sp.get("execution") or {}).get("mode") == "strategy":
            log("ejecución hold")
            runs["hold"] = self._sim(hold_params(sp))
        state = {"bars": self.data.bars, "params": random_params(sp), "kw": self._sim_kwargs(**pre)}
        seeds = [self.seed + k for k in range(self.random_runs)]
        random_rows = run_random(state, seeds, workers=self.workers, progress=log)
        return self.evaluate(runs, random_rows)

    def evaluate(self, runs: Dict[str, RankingBacktestResult], random_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        bot = runs["bot"]
        idx = bot.dates
        equities = {k: pd.Series(r.equity, index=r.dates) for k, r in runs.items()}
        benches = {}
        for b, s in self.data.benchmarks.items():
            seg = s.reindex(idx).ffill().dropna()
            if len(seg):
                benches[b] = seg / float(seg.iloc[0]) * self.initial_cash
        crisis_ref = benches.get("QQQ")
        if crisis_ref is None:
            crisis_ref = equities["bot"]
        crises = crisis_windows(crisis_ref / float(crisis_ref.iloc[0]))
        variants = {}
        for k, eq in list(equities.items()) + [(f"bench_{b}", s) for b, s in benches.items()]:
            row = {"metrics": metrics_by_period(eq, self.split, crises)}
            if k in runs:
                row["usage"] = capital_usage(runs[k])
            variants[k] = row
        validity = ranking_validity(bot, self.data.bars)
        bot_full = variants["bot"]["metrics"]["full"]
        rnd_pct = {"calmar": percentile_of(bot_full["calmar"], [r["calmar"] for r in random_rows]),
                   "cagr": percentile_of(bot_full["cagr"], [r["cagr"] for r in random_rows])}
        eqm = variants["equal"]["metrics"]

        def beats(half):
            a, b = variants["bot"]["metrics"][half]["calmar"], eqm[half]["calmar"]
            return a is not None and b is not None and a > b

        st = validity["ic_stats"]
        reading = {
            "beats_equal_both_halves": beats("half_a") and beats("half_b"),
            "ic_significant": bool(st["mean"] is not None and st["mean"] > 0 and st["t"] is not None and st["t"] > 2),
            "above_random_p80": bool(rnd_pct["calmar"] is not None and rnd_pct["calmar"] >= 80),
        }
        reading["ranking_adds"] = all(reading.values())
        return {
            "spec": {"name": self.spec.name, "symbols": self.spec.symbols, "frequency": self.spec.frequency,
                     "tolerance": self.spec.tolerance, "tolerance_mode": self.spec.tolerance_mode,
                     "params": self.spec.params, "proxies": self.spec.proxies, "note": self.spec.note},
            "start": str(idx[0].date()), "end": str(idx[-1].date()), "split": str(self.split.date()),
            "min_history": self.min_history, "random_runs": len(random_rows), "seed": self.seed,
            "costs": {"slippage": self.costs.slippage, "commission": self.costs.commission,
                      "margin_spread": self.costs.margin_spread, "maintenance": self.costs.maintenance,
                      "cash_yield": self.costs.cash_yield},
            "crises": [{"name": w["name"], "start": str(w["start"].date()), "end": str(w["end"].date())}
                       for w in crises],
            "variants": variants,
            "random": random_rows,
            "random_percentile": rnd_pct,
            "validity": validity,
            "correlation": {"QQQ": correlation(equities["bot"], benches.get("QQQ")),
                            "portfolio": correlation(equities["bot"], self.portfolio_series)},
            "reading": reading,
            "universe_entries": bot.universe_entries,
            "splices": self.data.splices,
            "margin_calls": bot.margin_calls,
            "warnings": bot.warnings,
            "last_weights": {s: float(w) for s, w in bot.weights.iloc[-1].items() if abs(w) > 1e-9},
            # series para el reporte (no van al JSON)
            "_equities": equities, "_benches": benches, "_weights": bot.weights, "_bot": bot,
        }


def json_safe(out: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in out.items() if not k.startswith("_")}


def portfolio_series(portfolio, calendar: pd.DatetimeIndex, start: str, end: Optional[str]) -> Optional[pd.Series]:
    """Retorno del portafolio actual: pesos de hoy (cantidad × último cierre) mantenidos constantes."""
    from apps.accounting.models import LogicalPosition

    qty: Dict[str, float] = {}
    for lp in LogicalPosition.objects.filter(portfolio=portfolio).select_related("instrument"):
        if lp.qty and float(lp.qty) > 0:
            qty[lp.instrument.symbol] = qty.get(lp.instrument.symbol, 0.0) + float(lp.qty)
    rets, vals = {}, {}
    for s, q in qty.items():
        df = align_to_calendar(download_bars(s, start, end), calendar)
        if df.empty:
            continue
        rets[s] = df[ADJ].pct_change()
        vals[s] = q * float(df["Close"].iloc[-1])
    if not vals:
        return None
    total = sum(vals.values())
    r = sum(pd.DataFrame(rets).fillna(0.0)[s] * (v / total) for s, v in vals.items())
    return (1 + r.reindex(calendar).fillna(0.0)).cumprod()


def backtest_run_payload(out: Dict[str, Any], initial_cash: float) -> Dict[str, Any]:
    """`metrics` y `equity_curve` con las claves del BacktestRun actual (ops/views.py)."""
    eq = out["_equities"]["bot"]
    bench = out["_benches"].get("QQQ")
    m = out["variants"]["bot"]["metrics"]["full"]
    bm = out["variants"].get("bench_QQQ", {}).get("metrics", {}).get("full", {})
    final = float(eq.iloc[-1])
    bfinal = float(bench.iloc[-1]) if bench is not None else None
    roi = (final / initial_cash - 1) * 100
    broi = (bfinal / initial_cash - 1) * 100 if bfinal else None
    step = max(1, len(eq) // 160)
    curve = []
    for i in list(range(0, len(eq), step)) + ([len(eq) - 1] if (len(eq) - 1) % step else []):
        d = eq.index[i]
        curve.append({"date": str(d.date()), "strategy_value": round(float(eq.iloc[i]), 2),
                      "benchmark_value": round(float(bench.get(d, np.nan)), 2) if bench is not None else None})
    pct = lambda v: round(v * 100, 2) if v is not None else None  # noqa: E731
    bot = out["_bot"]
    metrics = {
        "roi_pct": round(roi, 2), "cagr_pct": pct(m["cagr"]), "max_drawdown_pct": pct(m["max_dd"]),
        "sharpe_ratio": round(m["sharpe"], 2) if m["sharpe"] is not None else None,
        "sortino_ratio": round(m["sortino"], 2) if m["sortino"] is not None else None,
        "win_rate_pct": None, "profit_factor": None, "total_trades": len(bot.trades),
        "final_value": round(final, 2), "benchmark_final_value": round(bfinal, 2) if bfinal else None,
        "benchmark_roi_pct": round(broi, 2) if broi is not None else None,
        "benchmark_cagr_pct": pct(bm.get("cagr")), "benchmark_max_drawdown_pct": pct(bm.get("max_dd")),
        "alpha_vs_benchmark": round(roi - broi, 2) if broi is not None else None,
        "total_invested": initial_cash, "trades": bot.trades[-500:], "trade_markers": [],
        "margin_calls": bot.margin_calls, "margin_interest_paid": round(bot.interest_paid, 2),
        "ranking_backtest": {k: out[k] for k in ("reading", "random_percentile", "correlation", "splices",
                                                  "universe_entries", "warnings")}
        | {"ic_stats": out["validity"]["ic_stats"], "per_rank": out["validity"]["per_rank"]},
    }
    return {"metrics": metrics, "equity_curve": curve}
