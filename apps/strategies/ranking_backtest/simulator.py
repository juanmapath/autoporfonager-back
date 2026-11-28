"""
Simulador diario de bots ranked_allocation (05a §4). En cada día hábil t:

  1. Interés de margen sobre la caja negativa del día anterior (^IRX + spread) y, opcional,
     rendimiento T-bill de la caja positiva (mismas convenciones que el simulador de F5).
  2. Llamada de margen: si equity / exposición bruta < mantenimiento, se liquida todo y el bot no
     vuelve a entrar hasta la siguiente fecha de rebalanceo.
  3. Universo vigente: activos con al menos `min_history` barras hasta t.
  4. Señal: el MISMO `RankedAllocationEngine.compute_signal` del vivo, con barras hasta t, `_as_of=t`,
     ranking congelado fuera de fecha de rebalanceo y la sub-estrategia precalculada (si es causal).
  5. Órdenes con `decide_position_trade` (entradas/salidas siempre; redimensionar solo en fecha de
     rebalanceo del bot y con drift > tolerancia), ejecutadas al cierre con slippage y comisión.

Las señales usan el cierre sin ajustar (como la tabla Bar del vivo); la cartera se valora con el
cierre ajustado (dividendos incluidos).
"""
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from apps.fundamentals.metrics import METRIC_REGISTRY
from apps.strategies.engines.ranked_allocation import RankedAllocationEngine
from apps.strategies.leverage.simulator import SimCosts
from apps.strategies.ranking_backtest.data import ADJ, rebalance_flags
from apps.strategies.signals.catalog import STRATEGY_MAP
from apps.strategies.signals.sizing import POLICY_LAYERED, resolve_leverage_policy
from apps.trading.rebalance_policy import RebalanceConfig, decide_position_trade

DEFAULT_MIN_HISTORY = 253


def non_price_metrics(params: Dict[str, Any]) -> List[str]:
    out = []
    for m in params.get("metrics") or []:
        d = METRIC_REGISTRY.get(m.get("key"))
        if d is not None and d.source != "price":
            out.append(d.key)
    return out


def check_causal(fn, df: pd.DataFrame, params: Any, probes: int = 12, min_len: int = 260) -> bool:
    """La señal en t calculada sobre la serie completa == calculada sobre la serie recortada a t."""
    if df is None or len(df) <= min_len:
        return True
    sig_full, ind_full = fn(df, params)
    state_full = _states(sig_full, ind_full)
    for pos in np.linspace(min_len, len(df) - 1, probes).astype(int):
        sig_cut, ind_cut = fn(df.iloc[:pos + 1], params)
        if _states(sig_cut, ind_cut)[-1] != state_full[pos]:
            return False
    return True


def _states(sigs, ind) -> List[int]:
    """Estado activo (1/0) día a día con la misma regla que el engine (_resolve_active_signal_state)."""
    n = len(sigs)
    if isinstance(ind, pd.DataFrame) and "SignalType" in ind.columns and not ind.empty:
        return [0 if str(v).lower() in ("none", "nan", "") else 1 for v in ind["SignalType"].values]
    vals = sigs.values
    if (sigs == -1).any():
        out, in_pos = [], False
        for v in vals:
            if v == 1:
                in_pos = True
            elif v == -1:
                in_pos = False
            out.append(1 if in_pos else 0)
        return out
    return [1 if int(v) > 0 else 0 for v in vals][:n]


@dataclass
class RankingBacktestResult:
    dates: pd.DatetimeIndex
    equity: np.ndarray
    cash: np.ndarray
    exposure: np.ndarray                 # exposición bruta / equity
    weights: pd.DataFrame                # valor de cada posición / equity
    trades: List[Dict[str, Any]]
    rankings: List[Dict[str, Any]]       # por fecha en que se recalculó el ranking
    margin_calls: List[str]
    interest_paid: float
    cash_yield_earned: float
    turnover: float                      # suma |valor negociado| / equity medio, por año
    universe_entries: Dict[str, str]
    warnings: List[str] = field(default_factory=list)
    slippage_paid: float = 0.0
    commission_paid: float = 0.0
    targets: Optional[List[Dict[str, Decimal]]] = None   # exposiciones del engine por día (tests de paridad)
    diagnostics_last: Dict[str, Any] = field(default_factory=dict)


class _InstrumentStub:
    """Lo que MetricContext necesita del instrumento, sin tocar la base de datos."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.id = None

    def __bool__(self):
        return True


class RankingSimulator:
    def __init__(self, bars: Dict[str, pd.DataFrame], params: Dict[str, Any], *, start, end=None,
                 frequency: str = "monthly", tolerance: float = 0.0, tolerance_mode: str = "relative",
                 costs: Optional[SimCosts] = None, initial_cash: float = 100000.0,
                 min_history: int = DEFAULT_MIN_HISTORY, rates: Optional[pd.Series] = None,
                 regime_series: Optional[Dict[str, pd.Series]] = None, calendar: Optional[pd.DatetimeIndex] = None,
                 record_targets: bool = False, force_daily_sub_signals: bool = False,
                 ranking_override: Optional[Callable[[pd.Timestamp, List[str]], List[str]]] = None,
                 precomputed_sub: Optional[Dict[str, tuple]] = None):
        """`ranking_override(t, universe) -> orden`: en cada día de re-ranking se usa ese orden en lugar del
        score (variante de ranking aleatorio, 05a §5.1); el engine lo recibe como `frozen_ranking`."""
        bad = non_price_metrics(params)
        if bad:
            raise ValueError("El backtest de ranking B1 solo admite métricas de precio; estas requieren "
                             f"fundamentales históricos (B2): {', '.join(bad)}.")
        self.policy = resolve_leverage_policy(params)
        if self.policy.type == POLICY_LAYERED:
            raise ValueError("La política layered no está soportada en bots de ranking.")
        self.bars = {s: df for s, df in bars.items() if df is not None and not df.empty}
        self.symbols = list(bars.keys())
        self.params = dict(params)
        self.costs = costs or SimCosts()
        self.initial_cash = float(initial_cash)
        self.min_history = int(min_history)
        self.config = RebalanceConfig(frequency=frequency, tolerance=Decimal(str(tolerance)), mode=tolerance_mode)
        self.record_targets = record_targets
        self.ranking_override = ranking_override
        self.regime_series = regime_series or {}
        self.warnings: List[str] = []

        cal = calendar if calendar is not None else pd.DatetimeIndex(
            sorted(set().union(*[set(df.index) for df in self.bars.values()])))
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end) if end else cal[-1]
        self.index = cal[(cal >= start_ts) & (cal <= end_ts)]
        if len(self.index) == 0:
            raise ValueError("Rango de fechas sin datos.")
        self.flags = rebalance_flags(self.index, frequency)
        # tasa anual por día (decimal)
        if rates is not None and len(rates):
            r = rates.copy()
            r.index = pd.to_datetime(r.index)
            r = r[~r.index.duplicated(keep="last")].sort_index()
            self.rates = r.reindex(r.index.union(self.index)).ffill().reindex(self.index).fillna(0.0).values / 100.0
        else:
            self.rates = np.zeros(len(self.index))
        # posición de cada fecha en la serie de cada activo (-1 si aún no existe)
        self.pos = {s: df.index.get_indexer(self.index) for s, df in self.bars.items()}
        self.adj = {s: df[ADJ].values for s, df in self.bars.items()}

        # sub-estrategia: precálculo sobre la serie completa si es causal
        execution = params.get("execution") or {}
        self.exec_mode = execution.get("mode", "hold")
        self.sub_name = execution.get("strategy_name") or execution.get("strategy_function")
        self.sub_params = execution.get("params", execution.get("strategy_params", {}))
        self.sub_fn = STRATEGY_MAP.get(self.sub_name) if self.exec_mode == "strategy" and self.sub_name else None
        self.sub_pre: Dict[str, tuple] = {}
        if self.sub_fn is not None and precomputed_sub:
            self.sub_pre = dict(precomputed_sub)  # ya verificada y calculada por otra corrida sobre las mismas barras
        elif self.sub_fn is not None:
            causal = not force_daily_sub_signals and all(
                check_causal(self.sub_fn, df, self.sub_params) for df in self.bars.values())
            if causal:
                for s, df in self.bars.items():
                    try:
                        self.sub_pre[s] = self.sub_fn(df, self.sub_params)
                    except Exception:
                        pass
            else:
                self.warnings.append(f"La sub-estrategia {self.sub_name} no es causal sobre estos datos (o se "
                                     "forzó el cálculo diario): se recalcula cada día con las barras hasta t.")
        self.sub_daily = self.sub_fn is not None and not self.sub_pre

    # -------------------------------------------------------------------------------------------
    def _slice_sub(self, sym: str, p: int):
        sigs, ind = self.sub_pre[sym]
        return sigs.iloc[:p + 1], (ind.iloc[:p + 1] if isinstance(ind, pd.DataFrame) else ind)

    def _signal(self, engine, t, universe: List[str], frozen: Optional[List[str]], day_pos: Dict[str, int]):
        ohlcv = {s: self.bars[s].iloc[:day_pos[s] + 1] for s in universe}
        prm = dict(self.params)
        prm.update(_as_of=t.date(), _instruments={s: _InstrumentStub(s) for s in universe}, _statements={},
                   _partial_universe="cash")
        if frozen:
            prm["frozen_ranking"] = frozen
        else:
            prm.pop("frozen_ranking", None)
        if self.sub_pre:
            prm["_sub_signals"] = {s: self._slice_sub(s, day_pos[s]) for s in universe if s in self.sub_pre}
        if self.policy.uses_regimes and self.regime_series:
            prm["_regime_series"] = {k: v[v.index <= t] for k, v in self.regime_series.items()}
        return engine.compute_signal(ohlcv, prm, {})

    def run(self) -> RankingBacktestResult:
        engine = RankedAllocationEngine()
        n = len(self.index)
        cash = self.initial_cash
        shares: Dict[str, float] = {}
        equity_arr, cash_arr, expo_arr = np.zeros(n), np.zeros(n), np.zeros(n)
        weight_rows: List[Dict[str, float]] = []
        trades: List[Dict[str, Any]] = []
        rankings: List[Dict[str, Any]] = []
        margin_calls: List[str] = []
        targets_log: List[Dict[str, Decimal]] = []
        interest_paid = yield_earned = traded_value = slip_paid = comm_paid = 0.0
        entries: Dict[str, str] = {}
        last_order: Optional[List[str]] = None
        blocked = False
        diag: Dict[str, Any] = {}

        for i, t in enumerate(self.index):
            day_pos = {s: int(p[i]) for s, p in self.pos.items() if p[i] >= 0}
            px = {s: float(self.adj[s][day_pos[s]]) for s in day_pos}

            # 1. intereses / rendimiento de la caja
            if i > 0:
                if cash < 0 and self.costs.margin_interest:
                    it = -cash * (self.rates[i - 1] + self.costs.margin_spread) / 252.0
                    cash -= it
                    interest_paid += it
                elif cash > 0 and self.costs.cash_yield:
                    y = cash * max(0.0, self.rates[i - 1]) / 252.0
                    cash += y
                    yield_earned += y
            gross = sum(q * px.get(s, 0.0) for s, q in shares.items())
            equity = cash + gross

            # 2. llamada de margen
            if gross > 0 and equity / gross < self.costs.maintenance:
                margin_calls.append(str(t.date()))
                for s, q in list(shares.items()):
                    fill = px[s] * (1 - self.costs.slippage)
                    cash += q * fill - self.costs.commission
                    traded_value += q * fill
                    slip_paid += q * px[s] * self.costs.slippage
                    comm_paid += self.costs.commission
                    trades.append({"date": str(t.date()), "symbol": s, "side": "sell", "qty": q, "price": fill,
                                   "reason": "margin_call"})
                shares = {}
                blocked = True
                equity = cash
            if blocked and self.flags[i]:
                blocked = False

            # 3. universo vigente
            universe = [s for s in self.symbols if s in day_pos and day_pos[s] + 1 >= self.min_history]
            for s in universe:
                entries.setdefault(s, str(t.date()))

            # 4. señal
            targets: Dict[str, Decimal] = {}
            if universe:
                is_rank_day = self.flags[i] or last_order is None or set(last_order) != set(universe)
                if is_rank_day:
                    frozen = list(self.ranking_override(t, list(universe))) if self.ranking_override else None
                else:
                    frozen = last_order
                targets, diag = self._signal(engine, t, universe, frozen, day_pos)
                order = sorted(diag, key=lambda s: diag[s]["rank"])
                if is_rank_day:
                    rankings.append({"date": str(t.date()), "order": order,
                                     "scores": {s: diag[s]["composite_score"] for s in order}})
                last_order = order
            if self.record_targets:
                targets_log.append(dict(targets))
            if blocked:
                targets = {s: Decimal("0") for s in targets}

            # 5. órdenes
            eq_dec = Decimal(str(equity)) if equity > 0 else Decimal("0")
            for s in sorted(set(shares) | set(targets)):
                if s not in px:
                    continue
                price = px[s]
                cur = shares.get(s, 0.0)
                tgt = float(targets.get(s, Decimal("0"))) * equity / price if equity > 0 and price > 0 else 0.0
                ok, reason = decide_position_trade(
                    None, Decimal(str(cur)), Decimal(str(tgt)), Decimal(str(price)), eq_dec,
                    is_rebalance_date=bool(self.flags[i]), config=self.config)
                if not ok:
                    continue
                delta = tgt - cur
                if abs(delta) < 1e-12:
                    continue
                fill = price * (1 + self.costs.slippage) if delta > 0 else price * (1 - self.costs.slippage)
                cash -= delta * fill + self.costs.commission
                traded_value += abs(delta) * fill
                slip_paid += abs(delta) * price * self.costs.slippage
                comm_paid += self.costs.commission
                trades.append({"date": str(t.date()), "symbol": s, "side": "buy" if delta > 0 else "sell",
                               "qty": abs(delta), "price": fill, "reason": reason})
                if tgt <= 1e-12:
                    shares.pop(s, None)
                else:
                    shares[s] = tgt

            gross = sum(q * px[s] for s, q in shares.items())
            equity = cash + gross
            equity_arr[i], cash_arr[i] = equity, cash
            expo_arr[i] = gross / equity if equity > 0 else 0.0
            weight_rows.append({s: (q * px[s] / equity if equity > 0 else 0.0) for s, q in shares.items()})

        years = max(n / 252.0, 1e-9)
        avg_eq = float(np.mean(equity_arr)) if n else self.initial_cash
        return RankingBacktestResult(
            dates=self.index, equity=equity_arr, cash=cash_arr, exposure=expo_arr,
            weights=pd.DataFrame(weight_rows, index=self.index, columns=self.symbols).fillna(0.0),
            trades=trades, rankings=rankings, margin_calls=margin_calls, interest_paid=interest_paid,
            cash_yield_earned=yield_earned, turnover=(traded_value / avg_eq / years) if avg_eq > 0 else 0.0,
            universe_entries=entries, warnings=list(self.warnings), slippage_paid=slip_paid,
            commission_paid=comm_paid,
            targets=targets_log if self.record_targets else None, diagnostics_last=diag,
        )
