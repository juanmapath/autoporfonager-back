"""
Trazabilidad real diaria (NAV índice base 100) para Estrategias (`StrategyNavDaily`)
y Motores Inteligentes (`BundleNavDaily`).

Se ejecuta automáticamente al cierre de cada día hábil desde `accounting_daily_snapshot`
(apps/trading/tasks.py) para construir un track record real auditable sin proxies.
"""
import logging
from datetime import date
from decimal import Decimal
from typing import Dict, Optional, Tuple

from apps.accounting.models import BundleNavDaily, SleevePnlDaily, StrategyNavDaily
from apps.accounting.sleeves import external_flows
from apps.marketdata.models import Bar, LatestQuote
from apps.portfolios.models import RecommendedPortfolio
from apps.strategies.models import Signal, Strategy

logger = logging.getLogger(__name__)

BASE_NAV = Decimal("100.000000")
MAX_ABS_DAILY_RET = Decimal("0.50")  # guardrail anti-outlier de datos


def _clamp_ret(r: Decimal) -> Decimal:
    if r > MAX_ABS_DAILY_RET:
        return MAX_ABS_DAILY_RET
    if r < -MAX_ABS_DAILY_RET:
        return -MAX_ABS_DAILY_RET
    return r


def _strategy_return_from_sleeves(strategy: Strategy, as_of: date) -> Optional[Decimal]:
    """
    Calcula el retorno diario real (Time-Weighted) de la estrategia a partir de
    `SleevePnlDaily` de portafolios activos (priorizando Live > Sandbox > Paper).
    """
    rows = list(
        SleevePnlDaily.objects.filter(
            strategy=strategy,
            date=as_of,
            portfolio__status="active",
        ).select_related("portfolio")
    )
    if not rows:
        return None

    priority = {"live": 0, "sandbox": 1, "paper": 2}
    rows.sort(key=lambda r: (priority.get(r.portfolio.kind, 3), -float(r.sleeve_value)))

    for row in rows:
        prev = (
            SleevePnlDaily.objects.filter(
                portfolio=row.portfolio,
                strategy=strategy,
                date__lt=as_of,
            )
            .order_by("-date")
            .first()
        )
        if prev is None or prev.sleeve_value <= Decimal("0.01"):
            continue
        flows = external_flows(row.portfolio, strategy.id, prev.date, as_of)
        base = prev.sleeve_value + flows
        if base <= Decimal("0.01"):
            continue
        ret = row.pnl / base
        return _clamp_ret(ret.quantize(Decimal("0.00000001")))
    return None


def _instrument_close_pair(instrument_id: int, as_of: date) -> Optional[Tuple[Decimal, Decimal]]:
    """Devuelve (precio_previo, precio_actual) de un instrumento para calcular retorno diario."""
    bars = list(
        Bar.objects.filter(instrument_id=instrument_id, date__lte=as_of)
        .order_by("-date")[:2]
    )
    if len(bars) == 2 and bars[0].date == as_of and bars[1].close > 0:
        return bars[1].close, bars[0].close
    if len(bars) >= 1 and bars[0].close > 0:
        lq = LatestQuote.objects.filter(instrument_id=instrument_id).first()
        if lq and lq.price > 0:
            prev_bar = bars[1] if (bars[0].date == as_of and len(bars) == 2) else bars[0]
            if prev_bar.close > 0:
                return prev_bar.close, lq.price
    return None


def _strategy_return_from_signals_mtm(strategy: Strategy, as_of: date) -> Decimal:
    """
    Fallback Mark-to-Market cuando una estrategia aún no tiene sleeve activo con historial:
    usa las exposiciones vigentes al cierre anterior (Signal más reciente < as_of) y el
    retorno real de precio de los instrumentos operados.
    """
    version = strategy.versions.filter(status="live").first() or strategy.versions.order_by("-version").first()
    if version is None:
        return Decimal("0")

    traded = list(version.instruments.filter(role="traded").select_related("instrument"))
    if not traded:
        return Decimal("0")

    total_ret = Decimal("0")
    for si in traded:
        prev_sig = (
            Signal.objects.filter(
                version=version,
                instrument=si.instrument,
                as_of__date__lt=as_of,
            )
            .order_by("-as_of")
            .first()
        )
        if prev_sig is None or prev_sig.target_exposure == 0:
            continue
        pair = _instrument_close_pair(si.instrument_id, as_of)
        if pair is None:
            continue
        prev_px, curr_px = pair
        inst_ret = (curr_px - prev_px) / prev_px
        total_ret += prev_sig.target_exposure * si.weight * inst_ret

    return _clamp_ret(total_ret.quantize(Decimal("0.00000001")))


def record_daily_strategy_navs(as_of: date) -> Dict[int, Decimal]:
    """
    Registra (idempotente) el `StrategyNavDaily` de cada bot activo en `as_of`.
    Devuelve `{strategy_id: daily_return}` para alimentar `BundleNavDaily`.
    """
    returns_by_sid: Dict[int, Decimal] = {}
    strategies = Strategy.objects.filter(is_active=True).exclude(kind="cash_sweep")

    for strat in strategies:
        sleeve_ret = _strategy_return_from_sleeves(strat, as_of)
        if sleeve_ret is not None:
            daily_ret = sleeve_ret
            source = "live_sleeves"
        else:
            daily_ret = _strategy_return_from_signals_mtm(strat, as_of)
            source = "signals_mtm"

        prev = (
            StrategyNavDaily.objects.filter(strategy=strat, date__lt=as_of)
            .order_by("-date")
            .first()
        )
        prev_nav = prev.nav if prev else BASE_NAV
        prev_peak = prev.peak_nav if prev else BASE_NAV

        nav = (prev_nav * (Decimal("1") + daily_ret)).quantize(Decimal("0.000001"))
        peak = max(prev_peak, nav)
        dd = ((nav - peak) / peak).quantize(Decimal("0.000001")) if peak > 0 else Decimal("0")

        StrategyNavDaily.objects.update_or_create(
            strategy=strat,
            date=as_of,
            defaults={
                "nav": nav,
                "daily_return": daily_ret,
                "peak_nav": peak,
                "drawdown": dd,
                "source": source,
            },
        )
        returns_by_sid[strat.id] = daily_ret

    return returns_by_sid


def record_daily_bundle_navs(as_of: date, strategy_returns: Optional[Dict[int, Decimal]] = None) -> int:
    """
    Registra (idempotente) el `BundleNavDaily` de cada Motor Inteligente activo en `as_of`
    combinando los retornos reales diarios de sus bots vigentes ese día.
    """
    if strategy_returns is None:
        strategy_returns = {
            r.strategy_id: r.daily_return
            for r in StrategyNavDaily.objects.filter(date=as_of)
        }

    written = 0
    bundles = RecommendedPortfolio.objects.filter(is_active=True).prefetch_related("allocations")
    for bundle in bundles:
        allocs = list(bundle.allocations.all())
        if not allocs:
            continue

        daily_ret = Decimal("0")
        comp: Dict[str, float] = {}
        for a in allocs:
            w = a.target_weight
            if w <= 0:
                continue
            comp[str(a.strategy_id)] = float(w)
            s_ret = strategy_returns.get(a.strategy_id, Decimal("0"))
            daily_ret += w * s_ret

        daily_ret = _clamp_ret(daily_ret.quantize(Decimal("0.00000001")))
        prev = (
            BundleNavDaily.objects.filter(bundle=bundle, date__lt=as_of)
            .order_by("-date")
            .first()
        )
        prev_nav = prev.nav if prev else BASE_NAV
        prev_peak = prev.peak_nav if prev else BASE_NAV

        nav = (prev_nav * (Decimal("1") + daily_ret)).quantize(Decimal("0.000001"))
        peak = max(prev_peak, nav)
        dd = ((nav - peak) / peak).quantize(Decimal("0.000001")) if peak > 0 else Decimal("0")

        BundleNavDaily.objects.update_or_create(
            bundle=bundle,
            date=as_of,
            defaults={
                "nav": nav,
                "daily_return": daily_ret,
                "peak_nav": peak,
                "drawdown": dd,
                "bundle_version": bundle.version,
                "composition_snapshot": comp,
            },
        )
        written += 1

    return written


def record_live_nav_snapshots(as_of: date) -> dict:
    """Punto de entrada diario invocado al final de `accounting_daily_snapshot`."""
    strat_rets = record_daily_strategy_navs(as_of)
    bundle_count = record_daily_bundle_navs(as_of, strat_rets)
    logger.info(
        f"Live NAV snapshots @ {as_of}: {len(strat_rets)} estrategias, {bundle_count} Motores Inteligentes."
    )
    return {"strategies": len(strat_rets), "bundles": bundle_count}


def summarize_nav_history(rows) -> Optional[dict]:
    """
    Calcula métricas de track record real a partir de filas ordenadas cronológicamente
    de `StrategyNavDaily` o `BundleNavDaily`.
    """
    items = list(rows)
    if not items:
        return None
    first = items[0]
    last = items[-1]
    start_nav = float(first.nav)
    end_nav = float(last.nav)
    total_ret = ((end_nav / start_nav) - 1.0) * 100.0 if start_nav > 0 else 0.0
    min_dd = min(float(r.drawdown) for r in items) * 100.0
    days_span = (last.date - first.date).days

    cagr_pct = None
    if days_span >= 30 and start_nav > 0 and end_nav > 0:
        years = days_span / 365.25
        cagr_pct = round((((end_nav / start_nav) ** (1.0 / years)) - 1.0) * 100.0, 2)

    return {
        "observations": len(items),
        "since": first.date.isoformat(),
        "as_of": last.date.isoformat(),
        "current_nav": round(end_nav, 4),
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": cagr_pct,
        "max_drawdown_pct": round(min_dd, 2),
    }
