"""
Politica de rebalanceo en dos niveles.

Nivel 1 - Portafolio (capital entre bots): `Portfolio.rebalance_frequency / tolerance / mode`.
    En fecha de rebalanceo del portafolio, si alguna manga se desvia mas que la tolerancia se
    reajustan todas a `equity x target_weight` (transferencias de caja entre mangas).
Nivel 2 - Bot (capital entre los activos del bot): parametros de la version
    (`rebalance_frequency`, `rebalance_tolerance`, `rebalance_tolerance_mode`); si no estan
    definidos heredan los del portafolio.
"""
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from decimal import ROUND_DOWN
from typing import Dict, Iterable, Optional, Tuple

from apps.portfolios.models import Portfolio
from core.market_time import is_last_business_day

INHERIT_VALUES = (None, "", "inherit")


def is_portfolio_rebalance_date(portfolio: Portfolio, as_of_date: date) -> bool:
    """
    True si `as_of_date` es fecha de rebalanceo del portafolio:
    daily -> todos los dias de mercado; weekly / monthly / quarterly / quarterly_earnings -> ultimo dia
    habil del periodo; never -> solo por cambio de pesos o rebalanceo manual.
    """
    freq = portfolio.rebalance_frequency
    if freq == "never":
        return False
    return is_last_business_day(as_of_date, frequency=freq)


# Nombre anterior, conservado por compatibilidad.
is_periodic_rebalance_date = is_portfolio_rebalance_date


_PERIOD_MONTHS = {"quarterly": (3, 6, 9, 12), "quarterly_earnings": (2, 5, 8, 11)}


def _trading_days(start: date, end: date):
    """Sesiones NYSE entre start y end (ambos incluidos); sin calendario, lunes a viernes."""
    try:
        import pandas_market_calendars as mcal
        schedule = mcal.get_calendar("XNYS").schedule(start_date=start, end_date=end)
        return [ts.date() for ts in schedule.index]
    except Exception:
        days, d = [], start
        while d <= end:
            if d.weekday() < 5:
                days.append(d)
            d += timedelta(days=1)
        return days


def next_trading_day(from_date: date) -> date:
    """Primera sesion NYSE en o despues de `from_date`."""
    days = _trading_days(from_date, from_date + timedelta(days=14))
    return days[0] if days else from_date


def next_portfolio_rebalance_date(portfolio: Portfolio, from_date: date, horizon_days: int = 200) -> Optional[date]:
    """
    Primera fecha >= `from_date` en la que `is_portfolio_rebalance_date` es True (misma regla:
    ultima sesion de la semana / mes / trimestre). None con frecuencia `never`.
    Pide el calendario una sola vez en lugar de evaluar dia por dia.
    """
    freq = portfolio.rebalance_frequency
    if freq == "never":
        return None
    days = _trading_days(from_date, from_date + timedelta(days=horizon_days))
    for d, nxt in zip(days, days[1:]):
        if freq == "daily":
            return d
        if freq == "weekly":
            same_period = nxt.isocalendar()[:2] == d.isocalendar()[:2]
        else:
            same_period = (nxt.year, nxt.month) == (d.year, d.month)
        if same_period:
            continue
        if freq in _PERIOD_MONTHS and d.month not in _PERIOD_MONTHS[freq]:
            continue
        return d
    return None


@dataclass(frozen=True)
class RebalanceConfig:
    frequency: str
    tolerance: Decimal
    mode: str


def bot_rebalance_config(version, portfolio: Portfolio) -> RebalanceConfig:
    """Frecuencia/tolerancia/modo efectivos del bot; lo no definido hereda del portafolio."""
    params = (getattr(version, "params", None) or {}) if version is not None else {}
    freq = params.get("rebalance_frequency")
    tol = params.get("rebalance_tolerance")
    mode = params.get("rebalance_tolerance_mode")

    if freq in INHERIT_VALUES:
        freq = portfolio.rebalance_frequency
    if mode in INHERIT_VALUES:
        mode = portfolio.rebalance_tolerance_mode
    if tol in INHERIT_VALUES:
        tolerance = Decimal(str(portfolio.rebalance_tolerance))
    else:
        try:
            tolerance = Decimal(str(tol))
        except (InvalidOperation, ValueError):
            tolerance = Decimal(str(portfolio.rebalance_tolerance))
    return RebalanceConfig(frequency=freq, tolerance=tolerance, mode=mode)


def is_bot_rebalance_date(version, portfolio: Portfolio, as_of_date: date) -> bool:
    """Fecha de rebalanceo del bot (su propia frecuencia, o la del portafolio si no la define)."""
    freq = bot_rebalance_config(version, portfolio).frequency
    if freq == "never":
        return False
    return is_last_business_day(as_of_date, frequency=freq)


def position_drift(current_value: Decimal, target_value: Decimal, equity: Decimal, mode: str) -> Decimal:
    """
    relative: |current - target| / target   (deviation from the position's own target)
    absolute: |current - target| / equity   (deviation in portfolio weight points)
    """
    gap = abs(current_value - target_value)
    base = target_value if mode == "relative" else equity
    if base <= 0:
        return Decimal("1.0") if gap > 0 else Decimal("0.0")
    return gap / base


def needs_portfolio_reset(
    portfolio: Portfolio,
    sleeve_values: Dict[int, Decimal],
    target_weights: Dict[int, Decimal],
    equity: Decimal,
    is_rebalance_date: bool,
    allocation_changed: bool = False,
    force_rebalance: bool = False,
    missing_sleeve: bool = False,
) -> Tuple[bool, str]:
    """
    Decide si hay que reajustar TODAS las mangas a equity x target_weight:
      1. rebalanceo manual pendiente           -> "manual_rebalance"
      2. cambio de pesos / manga nueva         -> "allocation_change"
      3. fecha del portafolio y alguna manga fuera de banda -> "portfolio_band_exceeded"
    """
    if force_rebalance:
        return True, "manual_rebalance"
    if allocation_changed or missing_sleeve:
        return True, "allocation_change"
    if not is_rebalance_date or equity <= 0:
        return False, "no_reset"

    for sid, target_w in target_weights.items():
        actual_w = sleeve_values.get(sid, Decimal("0")) / equity
        gap = abs(actual_w - target_w)
        if portfolio.rebalance_tolerance_mode == "relative":
            drift = (gap / target_w) if target_w > 0 else (Decimal("1") if gap > 0 else Decimal("0"))
        else:
            drift = gap
        if drift > portfolio.rebalance_tolerance:
            return True, "portfolio_band_exceeded"
    return False, "within_band"


def band_exceeded(portfolio: Portfolio, sleeve_values: Dict[int, Decimal],
                  target_weights: Dict[int, Decimal], equity: Decimal) -> bool:
    """True si alguna manga de `target_weights` se desvia de su peso mas que la tolerancia del portafolio."""
    if equity <= 0:
        return False
    for sid, target_w in target_weights.items():
        actual_w = sleeve_values.get(sid, Decimal("0")) / equity
        gap = abs(actual_w - target_w)
        if portfolio.rebalance_tolerance_mode == "relative":
            drift = (gap / target_w) if target_w > 0 else (Decimal("1") if gap > 0 else Decimal("0"))
        else:
            drift = gap
        if drift > portfolio.rebalance_tolerance:
            return True
    return False


CENT = Decimal("0.01")


@dataclass
class FundingPlan:
    """
    Reajuste incremental por cambio de pesos: solo se mueven las mangas que cambian.
      transfers: {strategy_id: importe} (negativo = se recorta / libera, positivo = recibe)
      shortfall: {strategy_id: importe que no se pudo fondear con la caja disponible}
    """
    unassigned_cash: Decimal
    released: Decimal
    needed: Decimal
    funded: Decimal
    transfers: Dict[int, Decimal]
    shortfall: Dict[int, Decimal]

    @property
    def shortfall_total(self) -> Decimal:
        return sum(self.shortfall.values(), Decimal("0"))


def plan_incremental_funding(
    equity: Decimal,
    sleeve_values: Dict[int, Decimal],
    target_weights: Dict[int, Decimal],
    changed_ids: Iterable[int],
    removed_ids: Iterable[int] = (),
) -> FundingPlan:
    """
    Caja disponible = caja no asignada (equity - suma de mangas) + lo que liberan las mangas que bajan
    de peso (exceso sobre equity x peso nuevo) + el valor de las mangas eliminadas.
    Las mangas que suben reciben hasta equity x peso nuevo; si la caja no alcanza se reparte pro-rata
    a lo que necesita cada una y el resto queda como faltante (se completa en el proximo rebalanceo
    del portafolio). Las mangas sin cambio no se tocan.
    """
    changed = set(changed_ids)
    unassigned = max(equity - sum(sleeve_values.values(), Decimal("0")), Decimal("0"))
    releases: Dict[int, Decimal] = {}
    needs: Dict[int, Decimal] = {}
    for sid in changed:
        if sid not in target_weights:
            continue
        target = equity * target_weights[sid]
        current = sleeve_values.get(sid, Decimal("0"))
        if current > target:
            releases[sid] = current - target
        elif target > current:
            needs[sid] = target - current
    for sid in set(removed_ids) - set(target_weights):
        value = sleeve_values.get(sid, Decimal("0"))
        if value > 0:
            releases[sid] = value

    released = sum(releases.values(), Decimal("0"))
    needed = sum(needs.values(), Decimal("0"))
    pool = unassigned + released
    ratio = Decimal("1") if needed <= pool or needed == 0 else pool / needed

    transfers = {sid: -r.quantize(CENT) for sid, r in releases.items() if r.quantize(CENT) != 0}
    shortfall: Dict[int, Decimal] = {}
    for sid, need in needs.items():
        funded = (need * ratio).quantize(CENT, rounding=ROUND_DOWN)
        if funded != 0:
            transfers[sid] = funded
        missing = (need - funded).quantize(CENT)
        if missing >= CENT:
            shortfall[sid] = missing
    funded_total = sum((v for v in transfers.values() if v > 0), Decimal("0"))
    return FundingPlan(unassigned, released, needed, funded_total, transfers, shortfall)


def portfolio_rebalance_mode(
    portfolio: Portfolio,
    sleeve_values: Dict[int, Decimal],
    target_weights: Dict[int, Decimal],
    equity: Decimal,
    is_rebalance_date: bool,
    changed_ids: Iterable[int] = (),
    force_rebalance: bool = False,
    missing_sleeve: bool = False,
    funding_pending: bool = False,
    incremental_shortfall: bool = False,
) -> Tuple[str, str]:
    """
    Como se reajusta el capital entre mangas en este run: ("full" | "incremental" | "none", motivo).
      1. rebalanceo manual                                     -> full, "manual_rebalance"
      2. manga sin cuenta que no viene de un cambio de pesos   -> full, "allocation_change"
      3. fecha de rebalanceo del portafolio:
           faltante de fondeo pendiente de un cambio anterior, o el cambio de hoy no alcanza
           con la caja disponible                              -> full, "funding_catch_up"
           alguna manga SIN cambio fuera de banda              -> full, "portfolio_band_exceeded"
      4. cambio de pesos                                       -> incremental, "allocation_change"
      5. nada                                                  -> none
    """
    changed = set(changed_ids)
    if force_rebalance:
        return "full", "manual_rebalance"
    if missing_sleeve:
        return "full", "allocation_change"
    if is_rebalance_date and equity > 0:
        if funding_pending or (changed and incremental_shortfall):
            return "full", "funding_catch_up"
        unchanged = {sid: w for sid, w in target_weights.items() if sid not in changed}
        if band_exceeded(portfolio, sleeve_values, unchanged, equity):
            return "full", "portfolio_band_exceeded"
    if changed:
        return "incremental", "allocation_change"
    if not is_rebalance_date or equity <= 0:
        return "none", "no_reset"
    return "none", "within_band"


def decide_position_trade(
    portfolio: Portfolio,
    current_qty: Decimal,
    target_qty: Decimal,
    price: Decimal,
    equity: Decimal,
    is_rebalance_date: bool,
    allocation_changed: bool = False,
    force_rebalance: bool = False,
    config: Optional[RebalanceConfig] = None,
    portfolio_reset: bool = False,
    leverage_change: bool = False,
) -> Tuple[bool, str]:
    """
    Decides whether a sleeve position must be traded to its target on this run.
      1. Strategy entry / exit (flat <-> invested): always, every day.
      2. Manual rebalance requested, allocation weights changed or the sleeve was just reset
         by a portfolio rebalance: resize now.
      3. Bot rebalance date (`is_rebalance_date` refers to the BOT) and drift above the bot's
         tolerance: resize.
      4. Otherwise hold the current quantity.

    `config` is the bot's tolerance/mode (defaults to the portfolio's, as before).
    Returns: (should_trade, reason)
    """
    if current_qty == target_qty:
        return False, "no_change"
    if current_qty <= 0:
        return True, "signal_entry"
    if target_qty <= 0:
        return True, "signal_exit"

    if force_rebalance:
        return True, "manual_rebalance"
    if allocation_changed:
        return True, "allocation_change"
    if portfolio_reset:
        return True, "portfolio_reset"
    if leverage_change:
        # La politica layered (apply=daily) cambio el apalancamiento objetivo >= min_change hoy:
        # se redimensiona aunque no sea fecha de rebalanceo del bot.
        return True, "leverage_change"

    if not is_rebalance_date:
        return False, "hold_until_rebalance_date"

    tolerance = config.tolerance if config else portfolio.rebalance_tolerance
    mode = config.mode if config else portfolio.rebalance_tolerance_mode
    drift = position_drift(current_qty * price, target_qty * price, equity, mode)
    if drift > tolerance:
        return True, "bot_rebalance"
    return False, "hold_within_tolerance"
