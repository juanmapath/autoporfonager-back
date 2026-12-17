"""
Lógica de negocio de Motores Inteligentes (StrategyBundle / RecommendedPortfolio):
  - Defaults de plataforma para clientes (`apply_client_defaults`).
  - Compilación de pesos de Motores Inteligentes -> pesos de estrategias (`Allocation`).
  - Vista previa cliente-segura (sin exponer bots ni parámetros internos).
  - Guardado y cambios pendientes de Motores Inteligentes (`save_bundle_allocations`).
  - Propagación controlada de cambios del Admin a portafolios suscritos (`propagate_bundle_to_portfolios`).
  - Cálculo combinado de métricas de backtest (CAGR 1Y, CAGR 5Y, Max Drawdown, Sharpe).
"""
import logging
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from django.db import transaction
from django.utils import timezone

from apps.portfolios.allocation_changes import (
    APPLY_MODES,
    MAX_TOTAL_WEIGHT,
    WEIGHT_QUANTUM,
    AllocationChangeError,
    estimated_apply_date,
    next_session_date,
    preview_allocation_change,
    save_allocations,
)
from apps.portfolios.models import (
    ClientPlatformConfig,
    Portfolio,
    PortfolioBundleAllocation,
    RecommendedAllocation,
    RecommendedPortfolio,
)
from apps.strategies.models import Strategy

logger = logging.getLogger(__name__)


class BundleError(ValueError):
    """Error de validación de Motores Inteligentes o asignaciones de cliente (HTTP 400)."""


def apply_client_defaults(portfolio: Portfolio, save: bool = False) -> Portfolio:
    """Aplica la política operativa por defecto administrada por Staff a un portafolio cliente."""
    cfg = ClientPlatformConfig.get_solo()
    portfolio.rebalance_frequency = cfg.default_rebalance_frequency
    portfolio.rebalance_tolerance = cfg.default_rebalance_tolerance
    portfolio.rebalance_tolerance_mode = cfg.default_rebalance_tolerance_mode
    portfolio.cash_sweep_enabled = cfg.default_cash_sweep_enabled
    portfolio.cash_sweep_symbol = cfg.default_cash_sweep_symbol
    portfolio.cash_sweep_buffer_pct = cfg.default_cash_sweep_buffer_pct
    portfolio.cash_sweep_min_trade_usd = cfg.default_cash_sweep_min_trade_usd
    if save:
        portfolio.save(
            update_fields=[
                "rebalance_frequency",
                "rebalance_tolerance",
                "rebalance_tolerance_mode",
                "cash_sweep_enabled",
                "cash_sweep_symbol",
                "cash_sweep_buffer_pct",
                "cash_sweep_min_trade_usd",
                "updated_at",
            ]
        )
        portfolio.refresh_from_db()
    return portfolio


def _parse_bundle_items(items: Iterable[dict]) -> Dict[int, Decimal]:
    requested: Dict[int, Decimal] = {}
    for item in items or []:
        raw_bid = item.get("bundle") if "bundle" in item else item.get("bundle_id")
        try:
            bid = int(raw_bid)
            weight = Decimal(str(item.get("target_weight", 0))).quantize(WEIGHT_QUANTUM)
        except (TypeError, ValueError, InvalidOperation):
            raise BundleError(f"Asignación de Motor inválida: {item!r}")
        if weight < 0 or weight > 1:
            raise BundleError(
                f"El porcentaje del Motor {bid} debe estar entre 0% y 100% (recibido {weight * 100}%)."
            )
        requested[bid] = weight
    if requested:
        existing_ids = set(
            RecommendedPortfolio.objects.filter(id__in=requested.keys()).values_list("id", flat=True)
        )
        unknown = set(requested.keys()) - existing_ids
        if unknown:
            raise BundleError(f"Motores Inteligentes inexistentes: {sorted(unknown)}")
    return requested


def _effective_bundle_weight(pba: Optional[PortfolioBundleAllocation]) -> Decimal:
    if pba is None or not pba.enabled:
        return Decimal("0")
    return pba.target_weight


def compile_strategy_weights(bundle_weights: Dict[int, Decimal]) -> Dict[int, Decimal]:
    """
    Compila `{bundle_id: client_weight}` en `{strategy_id: compiled_weight}`:
        w_s = sum_b (w_client_b * w_bundle_b_s)
    Si el redondeo a 4 decimales hace que la suma supere 1.0000 por 0.0001..0.0005,
    ajusta el excedente sobre la estrategia de mayor peso para no violar MAX_TOTAL_WEIGHT.
    """
    active_bundles = {bid: w for bid, w in bundle_weights.items() if w > 0}
    if not active_bundles:
        return {}

    raw_totals: Dict[int, Decimal] = {}
    items = RecommendedAllocation.objects.filter(recommended_id__in=active_bundles.keys()).select_related("strategy")
    for item in items:
        bw = active_bundles.get(item.recommended_id, Decimal("0"))
        if bw <= 0 or item.target_weight <= 0:
            continue
        raw_totals[item.strategy_id] = raw_totals.get(item.strategy_id, Decimal("0")) + (bw * item.target_weight)

    compiled: Dict[int, Decimal] = {}
    for sid, val in raw_totals.items():
        q = val.quantize(WEIGHT_QUANTUM)
        if q > 0:
            compiled[sid] = q

    total = sum(compiled.values(), Decimal("0"))
    if total > Decimal("1.0000") and compiled:
        excess = total - Decimal("1.0000")
        largest_sid = max(compiled, key=lambda s: compiled[s])
        if compiled[largest_sid] > excess:
            compiled[largest_sid] = (compiled[largest_sid] - excess).quantize(WEIGHT_QUANTUM)

    return compiled


def compile_portfolio_strategy_items(portfolio: Portfolio, bundle_weights: Dict[int, Decimal]) -> List[dict]:
    """
    Devuelve la lista `[{"strategy": sid, "target_weight": Decimal}, ...]` lista para
    `save_allocations()`, poniendo explícitamente en 0 cualquier estrategia que estaba asignada
    o pendiente en el portafolio y ya no forma parte de los Motores seleccionados.
    """
    compiled = compile_strategy_weights(bundle_weights)
    existing_sids = set(portfolio.allocations.values_list("strategy_id", flat=True))
    pending_sids = set(
        portfolio.allocation_changes.filter(status="pending").values_list("strategy_id", flat=True)
    )
    all_sids = set(compiled.keys()) | existing_sids | pending_sids
    return [
        {"strategy": sid, "target_weight": compiled.get(sid, Decimal("0.0000"))}
        for sid in sorted(all_sids)
    ]


def _resolve_bundle_request(
    portfolio: Portfolio,
    items: Iterable[dict],
    apply_at: str,
    allow_unpublished: bool = False,
) -> dict:
    if apply_at not in APPLY_MODES:
        raise BundleError(f"apply_at debe ser uno de {APPLY_MODES} (recibido {apply_at!r}).")
    if apply_at == "next_rebalance" and portfolio.rebalance_frequency == "never":
        raise BundleError(
            "Este portafolio no tiene fecha de rebalanceo programada; usa 'next_session'."
        )

    requested = _parse_bundle_items(items)
    current_rows = {
        pba.bundle_id: pba
        for pba in portfolio.bundle_allocations.select_related("bundle").all()
    }
    bundles_by_id = {
        b.id: b
        for b in RecommendedPortfolio.objects.filter(
            id__in=(set(requested.keys()) | set(current_rows.keys()))
        ).prefetch_related("allocations")
    }

    # Validar publicación/actividad cuando el cliente intenta asignar o subir peso a un Motor
    if not allow_unpublished:
        for bid, new_w in requested.items():
            bundle = bundles_by_id[bid]
            old_w = _effective_bundle_weight(current_rows.get(bid))
            if new_w > old_w:
                if not bundle.is_active or not bundle.is_published:
                    raise BundleError(
                        f"El Motor Inteligente '{bundle.name}' no está disponible actualmente para nuevas asignaciones."
                    )
                if not bundle.allocations.exists():
                    raise BundleError(
                        f"El Motor Inteligente '{bundle.name}' aún no tiene estrategias configuradas."
                    )

    # Construir el mapa completo de pesos objetivo del portafolio
    current_weights = {bid: _effective_bundle_weight(row) for bid, row in current_rows.items()}
    future_weights = dict(current_weights)
    # Incluir pendientes previos que no se están sobreescribiendo
    for bid, row in current_rows.items():
        if row.pending_target_weight is not None and bid not in requested:
            future_weights[bid] = row.pending_target_weight
    future_weights.update(requested)

    total_weight = sum((w for w in future_weights.values() if w > 0), Decimal("0"))
    if total_weight > MAX_TOTAL_WEIGHT:
        raise BundleError(
            f"La suma de porcentajes de tus Motores Inteligentes no puede superar 100% (recibido {total_weight * 100:.2f}%)."
        )

    # Qué bundles efectivamente cambian respecto al estado vigente/pendiente
    changed_bundles: Dict[int, Tuple[Decimal, Decimal]] = {}
    for bid, new_w in requested.items():
        row = current_rows.get(bid)
        old_w = _effective_bundle_weight(row)
        if apply_at == "next_rebalance" and row is not None and row.pending_target_weight == new_w:
            continue
        if new_w != old_w or (row is not None and row.pending_target_weight is not None):
            changed_bundles[bid] = (old_w, new_w)

    return {
        "requested": requested,
        "current_rows": current_rows,
        "bundles_by_id": bundles_by_id,
        "current_weights": current_weights,
        "future_weights": future_weights,
        "total_weight": total_weight,
        "changed_bundles": changed_bundles,
    }


def _fmt_money(amount: Decimal) -> str:
    return f"${abs(amount):,.2f}"


def _fmt_pct(weight: Decimal) -> str:
    return f"{float(weight * 100):.2f}%".rstrip("0").rstrip(".") + "%"


def preview_bundle_allocation_change(
    portfolio: Portfolio,
    items: Iterable[dict],
    apply_at: str = "next_session",
) -> dict:
    """
    Vista previa 100% segura para clientes (caja negra): describe los movimientos por Motor
    Inteligente y la fecha estimada sin exponer bots ni parámetros internos.
    """
    apply_at = apply_at or "next_session"
    resolved = _resolve_bundle_request(portfolio, items, apply_at)
    future_weights = resolved["future_weights"]
    current_weights = resolved["current_weights"]
    bundles_by_id = resolved["bundles_by_id"]

    compiled_items = compile_portfolio_strategy_items(portfolio, future_weights)
    try:
        strat_plan = preview_allocation_change(portfolio, compiled_items, apply_at=apply_at)
    except AllocationChangeError as e:
        raise BundleError(str(e))

    equity = Decimal(str(strat_plan.get("equity", 0)))
    apply_date = strat_plan.get("apply_date")
    apply_trigger = strat_plan.get("apply_trigger")

    rows = []
    messages = []
    all_bids = sorted(
        set(current_weights.keys()) | set(future_weights.keys()),
        key=lambda b: (bundles_by_id[b].display_order, bundles_by_id[b].name),
    )
    for bid in all_bids:
        old_w = current_weights.get(bid, Decimal("0"))
        new_w = future_weights.get(bid, Decimal("0"))
        if old_w == 0 and new_w == 0:
            continue
        bundle = bundles_by_id[bid]
        old_val = (equity * old_w).quantize(Decimal("0.01"))
        new_val = (equity * new_w).quantize(Decimal("0.01"))
        delta_val = (new_val - old_val).quantize(Decimal("0.01"))

        if old_w == 0 and new_w > 0:
            action = "new"
            messages.append(
                f"{bundle.name} (nuevo, {_fmt_pct(new_w)}): se asignarán aprox. {_fmt_money(new_val)}."
            )
        elif new_w == 0 and old_w > 0:
            action = "removed"
            messages.append(
                f"{bundle.name} (se retira, {_fmt_pct(old_w)} → 0%): se liberan aprox. {_fmt_money(old_val)}."
            )
        elif new_w > old_w:
            action = "increased"
            messages.append(
                f"{bundle.name} ({_fmt_pct(old_w)} → {_fmt_pct(new_w)}): recibe aprox. +{_fmt_money(delta_val)}."
            )
        elif new_w < old_w:
            action = "decreased"
            messages.append(
                f"{bundle.name} ({_fmt_pct(old_w)} → {_fmt_pct(new_w)}): se reducen aprox. {_fmt_money(delta_val)}."
            )
        else:
            action = "unchanged"

        rows.append(
            {
                "bundle_id": bid,
                "bundle_slug": bundle.slug,
                "bundle_name": bundle.name,
                "old_weight": float(old_w),
                "new_weight": float(new_w),
                "current_estimated_value": float(old_val),
                "target_value": float(new_val),
                "delta_value": float(delta_val),
                "action": action,
            }
        )

    total_w = resolved["total_weight"]
    unassigned_w = max(Decimal("1.0000") - total_w, Decimal("0.0000"))
    if unassigned_w > Decimal("0.0001"):
        unassigned_val = (equity * unassigned_w).quantize(Decimal("0.01"))
        sweep_hint = (
            " (rentando automáticamente con Cash Sweep activo)"
            if portfolio.cash_sweep_enabled
            else " (sin invertir; puedes activar Cash Sweep para rentarlo)"
        )
        messages.append(
            f"Quedará {_fmt_pct(unassigned_w)} (~{_fmt_money(unassigned_val)}) en efectivo libre{sweep_hint}."
        )

    return {
        "apply_at": apply_at,
        "apply_date": apply_date,
        "apply_trigger": apply_trigger,
        "equity": float(equity),
        "total_weight": float(total_w),
        "unassigned_weight": float(unassigned_w),
        "changed": bool(resolved["changed_bundles"]),
        "bundles": rows,
        "messages": messages,
    }


def save_bundle_allocations(
    portfolio: Portfolio,
    items: Iterable[dict],
    apply_at: str = "next_session",
    source: str = "bundle_allocation",
    allow_unpublished: bool = False,
) -> dict:
    """
    Guarda la asignación de Motores Inteligentes del cliente y compila automáticamente
    los pesos de estrategias (`Allocation`) usando `save_allocations()`.
    """
    apply_at = apply_at or "next_session"
    resolved = _resolve_bundle_request(portfolio, items, apply_at, allow_unpublished=allow_unpublished)
    future_weights = resolved["future_weights"]
    current_rows = resolved["current_rows"]
    bundles_by_id = resolved["bundles_by_id"]

    if not resolved["changed_bundles"]:
        return {
            "apply_at": apply_at,
            "changed": False,
        }

    compiled_items = compile_portfolio_strategy_items(portfolio, future_weights)

    with transaction.atomic():
        try:
            save_allocations(portfolio, compiled_items, apply_at=apply_at, source=source)
        except AllocationChangeError as e:
            raise BundleError(str(e))

        for bid, new_w in future_weights.items():
            row = current_rows.get(bid)
            bundle = bundles_by_id[bid]
            if apply_at == "next_session":
                if row is not None:
                    row.target_weight = new_w
                    row.enabled = new_w > 0
                    row.pending_target_weight = None
                    row.synced_bundle_version = bundle.version
                    row.save(
                        update_fields=[
                            "target_weight",
                            "enabled",
                            "pending_target_weight",
                            "synced_bundle_version",
                            "updated_at",
                        ]
                    )
                elif new_w > 0:
                    PortfolioBundleAllocation.objects.create(
                        portfolio=portfolio,
                        bundle=bundle,
                        target_weight=new_w,
                        pending_target_weight=None,
                        synced_bundle_version=bundle.version,
                        enabled=True,
                    )
            else:
                # next_rebalance: mantener target_weight vigente y guardar pending_target_weight
                if row is not None:
                    pending_val = None if new_w == _effective_bundle_weight(row) else new_w
                    row.pending_target_weight = pending_val
                    row.save(update_fields=["pending_target_weight", "updated_at"])
                elif new_w > 0:
                    PortfolioBundleAllocation.objects.create(
                        portfolio=portfolio,
                        bundle=bundle,
                        target_weight=Decimal("0.0000"),
                        pending_target_weight=new_w,
                        synced_bundle_version=bundle.version,
                        enabled=False,
                    )

    return {
        "apply_at": apply_at,
        "changed": True,
    }


def pending_bundle_changes_payload(portfolio: Portfolio) -> dict:
    """Resumen cliente-seguro de cambios de Motores Inteligentes pendientes."""
    pending_rows = list(
        portfolio.bundle_allocations.filter(pending_target_weight__isnull=False).select_related("bundle")
    )
    apply_date, trigger = estimated_apply_date(portfolio) if pending_rows else (None, None)
    return {
        "pending_bundle_changes": [
            {
                "bundle_id": r.bundle_id,
                "bundle_slug": r.bundle.slug,
                "bundle_name": r.bundle.name,
                "old_weight": float(r.target_weight if r.enabled else Decimal("0")),
                "new_weight": float(r.pending_target_weight),
            }
            for r in pending_rows
        ],
        "estimated_apply_date": apply_date.isoformat() if apply_date else None,
        "apply_trigger": trigger,
    }


def propagate_bundle_to_portfolios(
    bundle: RecommendedPortfolio,
    apply_at: str = "next_rebalance",
    dry_run: bool = False,
) -> dict:
    """
    Propaga la versión actual de un Motor Inteligente (`bundle`) a todos los portafolios
    activos en modo `managed_bundles` que lo tengan asignado.
    """
    if apply_at not in APPLY_MODES:
        raise BundleError(f"apply_at debe ser uno de {APPLY_MODES} (recibido {apply_at!r}).")

    links = list(
        PortfolioBundleAllocation.objects.filter(
            bundle=bundle,
            portfolio__management_mode="managed_bundles",
            portfolio__status="active",
        )
        .select_related("portfolio", "portfolio__user")
    )
    active_links = [
        link
        for link in links
        if (link.enabled and link.target_weight > 0)
        or (link.pending_target_weight is not None and link.pending_target_weight > 0)
    ]

    affected = []
    for link in active_links:
        p = link.portfolio
        eff_w = link.pending_target_weight if link.pending_target_weight is not None else link.target_weight
        affected.append(
            {
                "portfolio_id": p.id,
                "portfolio_name": p.name,
                "user_email": p.user.email,
                "kind": p.kind,
                "weight": float(eff_w),
                "current_version": link.synced_bundle_version,
                "is_outdated": link.synced_bundle_version < bundle.version,
            }
        )

    outdated_count = sum(1 for a in affected if a["is_outdated"])
    if dry_run:
        return {
            "bundle_id": bundle.id,
            "bundle_name": bundle.name,
            "bundle_version": bundle.version,
            "apply_at": apply_at,
            "total_subscribed": len(affected),
            "outdated_count": outdated_count,
            "affected_portfolios": affected,
        }

    updated_count = 0
    errors = []
    for link in active_links:
        portfolio = link.portfolio
        all_pbas = list(portfolio.bundle_allocations.select_related("bundle").all())
        effective_bundle_weights: Dict[int, Decimal] = {}
        for pba in all_pbas:
            w = (
                pba.pending_target_weight
                if pba.pending_target_weight is not None
                else (pba.target_weight if pba.enabled else Decimal("0"))
            )
            if w > 0:
                effective_bundle_weights[pba.bundle_id] = w

        compiled_items = compile_portfolio_strategy_items(portfolio, effective_bundle_weights)
        port_apply_at = apply_at
        if port_apply_at == "next_rebalance" and portfolio.rebalance_frequency == "never":
            port_apply_at = "next_session"

        try:
            with transaction.atomic():
                save_allocations(
                    portfolio,
                    compiled_items,
                    apply_at=port_apply_at,
                    source="bundle_admin_sync",
                )
                link.synced_bundle_version = bundle.version
                link.save(update_fields=["synced_bundle_version", "updated_at"])
            updated_count += 1
        except Exception as e:
            logger.exception(f"Error propagando Motor {bundle.slug} al portafolio {portfolio.id}: {e}")
            errors.append({"portfolio_id": portfolio.id, "error": str(e)})

    return {
        "bundle_id": bundle.id,
        "bundle_name": bundle.name,
        "bundle_version": bundle.version,
        "apply_at": apply_at,
        "total_subscribed": len(affected),
        "updated_count": updated_count,
        "errors": errors,
    }


def _series_metrics(eq: pd.Series) -> Tuple[float, float]:
    """Devuelve (cagr_pct, max_drawdown_pct) de una serie de equity indexada por fecha."""
    if len(eq) < 2 or float(eq.iloc[0]) <= 0:
        return 0.0, 0.0
    days = max((eq.index[-1] - eq.index[0]).days, 1)
    years_cov = max(days / 365.25, 0.1)
    cagr = (((float(eq.iloc[-1]) / float(eq.iloc[0])) ** (1.0 / years_cov)) - 1.0) * 100.0
    cum_max = eq.cummax()
    dd = (eq - cum_max) / cum_max
    max_dd = float(dd.min() * 100.0) if not dd.empty else 0.0
    return round(cagr, 2), round(max_dd, 2)


def _simulate_spy_mode_b_proxy(
    start_str: str,
    end_str: str,
    vol_mult: float = 1.5,
    spy_cache: Optional[Dict[str, pd.Series]] = None,
) -> pd.Series:
    """
    Proxy SPY Modo B (prudente): conserva el retorno compuesto esperado de SPY (1.0x CAGR)
    pero escala las desviaciones diarias alrededor de la media por `vol_mult` (1.5x),
    reflejando ~1.5x de volatilidad y drawdowns sin inflar artificialmente el CAGR.
    """
    from apps.strategies.backtest import fetch_historical_ohlcv

    cache_key = f"SPY:{start_str}:{end_str}"
    if spy_cache is not None and cache_key in spy_cache:
        spy_close = spy_cache[cache_key]
    else:
        df_spy = fetch_historical_ohlcv("SPY", start_str, end_str)
        start_ts = pd.Timestamp(start_str)
        end_ts = pd.Timestamp(end_str)
        df_spy = df_spy[(df_spy.index >= start_ts) & (df_spy.index <= end_ts)]
        if len(df_spy) < 2:
            raise BundleError("No se pudieron obtener suficientes datos históricos de SPY para el proxy.")
        spy_close = df_spy["Close"].astype(float).sort_index()
        spy_close = spy_close[~spy_close.index.duplicated(keep="last")]
        if spy_cache is not None:
            spy_cache[cache_key] = spy_close

    log_ret = np.log(spy_close / spy_close.shift(1)).dropna()
    mean_lr = float(log_ret.mean())
    scaled_lr = mean_lr + float(vol_mult) * (log_ret - mean_lr)
    scaled_lr = scaled_lr.clip(lower=-0.5, upper=0.5)

    # Reconstruir curva desde 100,000 preservando índice de fechas exacto
    cum_lr = np.concatenate([[0.0], np.cumsum(scaled_lr.values)])
    vals = 100000.0 * np.exp(cum_lr)
    return pd.Series(vals, index=spy_close.index)


def _simulate_hold_bot(version, start_str: str, end_str: str) -> pd.Series:
    """Simula un bot `hold` (Buy & Hold ponderado de sus instrumentos configurados)."""
    from apps.strategies.backtest import fetch_historical_ohlcv

    insts = list(version.instruments.filter(role="traded").select_related("instrument"))
    if not insts:
        insts = list(version.instruments.all().select_related("instrument"))
    if not insts:
        raise BundleError("Bot Hold sin instrumentos configurados.")

    start_ts = pd.Timestamp(start_str)
    end_ts = pd.Timestamp(end_str)
    cols: Dict[str, pd.Series] = {}
    weights: Dict[str, float] = {}
    for si in insts:
        sym = si.instrument.symbol.strip().upper()
        df = fetch_historical_ohlcv(sym, start_str, end_str)
        df = df[(df.index >= start_ts) & (df.index <= end_ts)]
        if len(df) >= 2:
            s = df["Close"].astype(float).sort_index()
            cols[sym] = s[~s.index.duplicated(keep="last")]
            weights[sym] = max(float(si.weight or 1.0), 0.0)

    if not cols:
        raise BundleError("No se encontraron datos históricos para los instrumentos del bot Hold.")

    df_all = pd.DataFrame(cols).sort_index().ffill().dropna()
    total_w = sum(weights.values()) or 1.0
    norm = df_all / df_all.iloc[0]
    weighted = sum(norm[sym] * (weights[sym] / total_w) for sym in cols)
    return (weighted * 100000.0).astype(float)


def _simulate_ranked_price_only_bot(
    strat: Strategy,
    version,
    start_str: str,
    end_str: str,
) -> Tuple[Optional[pd.Series], Optional[str]]:
    """
    Si el bot `ranked_allocation` usa solo métricas de precio, lo simula con paridad real
    mediante `RankingSimulator`. Devuelve `(equity_series, None)` o `(None, motivo_fallback)`.
    """
    from apps.strategies.ranking_backtest.data import align_to_calendar, download_bars, nyse_trading_days
    from apps.strategies.ranking_backtest.simulator import RankingSimulator, non_price_metrics

    params = dict(version.params or {})
    bad_metrics = non_price_metrics(params)
    if bad_metrics:
        return None, f"Métricas fundamentales sin historia 5a ({', '.join(bad_metrics)})"

    insts = list(version.instruments.filter(role="traded").select_related("instrument"))
    symbols = [si.instrument.symbol.strip().upper() for si in insts if si.instrument_id]
    if not symbols:
        raw_u = params.get("universe") or []
        symbols = [str(s).strip().upper() for s in raw_u if str(s).strip()]
    if not symbols:
        return None, "Universo vacío en bot ranked_allocation"

    start_dt = date.fromisoformat(start_str)
    pad_start = (start_dt - timedelta(days=400)).isoformat()
    calendar = nyse_trading_days(pad_start, end_str)

    bars: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        raw_df = download_bars(sym, pad_start, end_str)
        aligned = align_to_calendar(raw_df, calendar)
        if not aligned.empty:
            bars[sym] = aligned

    if not bars:
        return None, "Sin datos históricos suficientes para el universo de ranking"

    freq = str(params.get("rebalance_frequency") or "monthly")
    try:
        sim = RankingSimulator(
            bars=bars,
            params=params,
            start=start_str,
            end=end_str,
            frequency=freq,
            initial_cash=100000.0,
            calendar=calendar,
        )
        res = sim.run()
        eq = pd.Series(res.equity, index=res.dates, dtype=float)
        if len(eq) < 2:
            return None, "Rango de simulación insuficiente para ranking"
        return eq, None
    except Exception as e:
        logger.warning(f"Fallback a proxy SPY para bot ranked '{strat.name}': {e}")
        return None, str(e)


def _simulate_ranked_strategy_per_ticker(
    strat: Strategy,
    version,
    start_str: str,
    end_str: str,
) -> Tuple[Optional[pd.Series], Optional[dict]]:
    """
    Para bots `ranked_allocation` con métricas fundamentales pero en `execution.mode == "strategy"`
    (ej. MAG10, SPECULATOR LESS50B, Disruptive Tech con Combo_ZCrossDema):
    simula la sub-estrategia real en cada ticker del universo y combina los retornos equiponderados
    (1/N entre los tickers con historia vigente en cada fecha, sin truncar por IPOs recientes).
    """
    from apps.strategies.backtest import BacktestEngine

    params = dict(version.params or {})
    execution = params.get("execution") or {}
    exec_mode = str(execution.get("mode") or "hold").strip().lower()
    if exec_mode != "strategy":
        return None, None

    sub_name = execution.get("strategy_name") or execution.get("strategy_function")
    sub_params = execution.get("params", execution.get("strategy_params", {}))
    if not sub_name:
        return None, None

    insts = list(version.instruments.filter(role="traded").select_related("instrument"))
    symbols = [si.instrument.symbol.strip().upper() for si in insts if si.instrument_id]
    if not symbols:
        raw_u = params.get("universe") or []
        symbols = [str(s).strip().upper() for s in raw_u if str(s).strip()]
    if not symbols:
        return None, None

    engine = BacktestEngine(initial_cash=100000.0)
    base_lev = float(params.get("leverage", 1.0) or 1.0)
    max_lev = float(params.get("max_leverage", base_lev) or base_lev)
    ticker_series: Dict[str, pd.Series] = {}

    for sym in symbols:
        try:
            res = engine.run_for_config(
                bot_type="one_strategy",
                traded_symbol=sym,
                signal_symbol=sym,
                strategies=[{"strategy_name": sub_name, "params": sub_params}],
                start_date=start_str,
                end_date=end_str,
                leverage=base_lev,
                max_leverage=max_lev,
                use_dynamic_leverage=False,
            )
            curve = res.get("equity_curve") or []
            if len(curve) < 2:
                continue
            idx = pd.to_datetime([pt["date"] for pt in curve])
            s = pd.Series([float(pt["strategy_value"]) for pt in curve], index=idx).sort_index()
            s = s[~s.index.duplicated(keep="last")]
            if len(s) >= 2:
                ticker_series[sym] = s
        except Exception as e:
            logger.warning(f"Omitiendo ticker {sym} en simulación por ticker de '{strat.name}': {e}")

    if not ticker_series:
        return None, None

    # Unir sobre todas las fechas disponibles; solo ffill después del primer dato de cada ticker (sin bfill)
    all_dates = pd.DatetimeIndex(sorted(set().union(*[set(s.index) for s in ticker_series.values()])))
    df = pd.DataFrame(index=all_dates)
    for sym, s in ticker_series.items():
        first_dt = s.index[0]
        aligned = s.reindex(all_dates).ffill()
        aligned[aligned.index < first_dt] = np.nan
        df[sym] = aligned

    # Retorno equiponderado (1/N) sobre los tickers ya listados en cada paso
    rets = df.pct_change(fill_method=None)
    avg_ret = rets.mean(axis=1, skipna=True).fillna(0.0)
    eq = (100000.0 * (1.0 + avg_ret).cumprod()).astype(float)
    if len(eq) < 2:
        return None, None

    return eq, {
        "strategy_name": sub_name,
        "tickers_used": len(ticker_series),
        "tickers_total": len(symbols),
    }


def compute_bundle_backtest_metrics(
    strategy_weights: List[Tuple[Strategy, Decimal]],
    years: int = 5,
    end_date: Optional[str] = None,
    proxy_vol_mult: float = 1.5,
) -> dict:
    """
    Simula cada bot del Motor Inteligente durante los últimos `years` años, combina las curvas
    ponderadas con rebalanceo mensual y devuelve CAGR 1Y, CAGR 5Y, Max Drawdown, Sharpe y
    desglose transparente de simulación por bot:
      - Bots técnicos -> BacktestEngine real.
      - Bots ranked_allocation solo precio -> RankingSimulator real.
      - Bots hold -> Buy & Hold real del universo.
      - Bots ranked_allocation con fundamentales -> Proxy SPY Modo B (CAGR 1x SPY, Vol/DD 1.5x).
    """
    from apps.strategies.backtest import BacktestEngine

    valid_pairs = [(s, Decimal(str(w))) for s, w in strategy_weights if Decimal(str(w)) > 0]
    if not valid_pairs:
        raise BundleError("Debes incluir al menos un bot con peso > 0% para calcular métricas.")

    total_w = sum((w for _, w in valid_pairs), Decimal("0"))
    if total_w <= 0:
        raise BundleError("La suma de pesos debe ser mayor que 0%.")

    end_dt = date.fromisoformat(end_date) if end_date else timezone.now().date()
    start_dt = end_dt - timedelta(days=int(round(years * 365.25)))
    start_str = start_dt.isoformat()
    end_str = end_dt.isoformat()

    engine = BacktestEngine(initial_cash=100000.0)
    series_map: Dict[int, pd.Series] = {}
    weights_float: Dict[int, float] = {}
    per_strategy_summary = []
    spy_cache: Dict[str, pd.Series] = {}
    proxy_weight_accum = 0.0

    for strat, w in valid_pairs:
        version = strat.versions.filter(status="live").first() or strat.versions.order_by("-version").first()
        params = (version.params or {}) if version else {}
        bot_type = params.get("bot_type") or strat.kind or "one_strategy"
        norm_w = float(w / total_w)

        vals: Optional[pd.Series] = None
        sim_mode = "real_backtest"
        sim_label = "Backtest Real"
        sim_note = ""

        if bot_type == "ranked_allocation":
            if version is not None:
                vals, fallback_reason = _simulate_ranked_price_only_bot(strat, version, start_str, end_str)
            else:
                vals, fallback_reason = None, "Sin versión activa configurada"

            if vals is not None:
                sim_mode = "real_ranking"
                sim_label = "Ranking Real (Precio)"
                sim_note = "Simulado con RankingSimulator sobre métricas de precio."
            else:
                # Si usa fundamentales pero opera en modo estrategia (ej. Combo_ZCrossDema), simular por ticker
                ticker_vals, ticker_meta = (
                    _simulate_ranked_strategy_per_ticker(strat, version, start_str, end_str)
                    if version is not None
                    else (None, None)
                )
                if ticker_vals is not None and ticker_meta is not None:
                    vals = ticker_vals
                    sim_mode = "real_ticker_strategy"
                    sim_label = (
                        f"Estrategia/Ticker ({ticker_meta['strategy_name']} · "
                        f"{ticker_meta['tickers_used']}/{ticker_meta['tickers_total']})"
                    )
                    sim_note = (
                        f"Simulación 1/N ejecutando {ticker_meta['strategy_name']} sobre "
                        f"{ticker_meta['tickers_used']} tickers del universo."
                    )
                else:
                    vals = _simulate_spy_mode_b_proxy(start_str, end_str, vol_mult=proxy_vol_mult, spy_cache=spy_cache)
                    sim_mode = "proxy_spy_mode_b"
                    sim_label = f"Proxy SPY (1x CAGR · {proxy_vol_mult:g}x Vol)"
                    sim_note = fallback_reason or "Proxy SPY Modo B para bot en Hold Directo con fundamentales."
                    proxy_weight_accum += norm_w

        elif bot_type == "hold":
            if version is not None:
                vals = _simulate_hold_bot(version, start_str, end_str)
                sim_mode = "real_hold"
                sim_label = "Hold Real"
                sim_note = "Buy & Hold histórico del activo configurado."
            else:
                vals = _simulate_spy_mode_b_proxy(start_str, end_str, vol_mult=proxy_vol_mult, spy_cache=spy_cache)
                sim_mode = "proxy_spy_mode_b"
                sim_label = f"Proxy SPY (1x CAGR · {proxy_vol_mult:g}x Vol)"
                sim_note = "Sin versión activa configurada; se usó Proxy SPY Modo B."
                proxy_weight_accum += norm_w

        else:
            res = engine.run_for_strategy(strat, start_date=start_str, end_date=end_str)
            curve = res.get("equity_curve") or []
            if len(curve) < 2:
                raise BundleError(f"El backtest del bot '{strat.name}' no devolvió suficientes datos.")
            idx = pd.to_datetime([pt["date"] for pt in curve])
            vals = pd.Series([float(pt["strategy_value"]) for pt in curve], index=idx).sort_index()
            vals = vals[~vals.index.duplicated(keep="last")]
            sim_mode = "real_backtest"
            sim_label = "Backtest Real"

        cagr_ind, dd_ind = _series_metrics(vals)
        series_map[strat.id] = vals
        weights_float[strat.id] = norm_w
        per_strategy_summary.append(
            {
                "strategy_id": strat.id,
                "strategy_name": strat.name,
                "weight": float(w),
                "simulation_mode": sim_mode,
                "simulation_label": sim_label,
                "simulation_note": sim_note,
                "cagr_pct": cagr_ind,
                "max_drawdown_pct": dd_ind,
            }
        )

    df = pd.DataFrame(series_map).sort_index().ffill().dropna()
    if len(df) < 2:
        raise BundleError("No hay suficientes fechas superpuestas entre los bots seleccionados.")

    returns = df.pct_change().fillna(0.0)
    dates = df.index

    # Simulación de portafolio combinado con rebalanceo mensual (alineado al default de clientes)
    sids = list(df.columns)
    sleeve_vals = {sid: 100000.0 * weights_float[sid] for sid in sids}
    combined = np.zeros(len(dates))
    prev_month = (dates[0].year, dates[0].month)

    for i, dt in enumerate(dates):
        if i > 0:
            for sid in sids:
                sleeve_vals[sid] *= 1.0 + float(returns[sid].iloc[i])
        total_eq = sum(sleeve_vals.values())
        combined[i] = total_eq

        cur_month = (dt.year, dt.month)
        if i > 0 and cur_month != prev_month:
            for sid in sids:
                sleeve_vals[sid] = total_eq * weights_float[sid]
            prev_month = cur_month

    eq = pd.Series(combined, index=dates)

    # CAGR ventana completa (5 años por defecto)
    total_days = max((dates[-1] - dates[0]).days, 1)
    years_covered = total_days / 365.25
    cagr_full = (((float(eq.iloc[-1]) / float(eq.iloc[0])) ** (1.0 / max(years_covered, 0.1))) - 1.0) * 100.0

    # CAGR último año (365 días hacia atrás desde la última fecha)
    cutoff_1y = dates[-1] - pd.Timedelta(days=365)
    eq_1y = eq[eq.index >= cutoff_1y]
    if len(eq_1y) >= 2:
        days_1y = max((eq_1y.index[-1] - eq_1y.index[0]).days, 1)
        yrs_1y = max(days_1y / 365.25, 0.1)
        cagr_1y = (((float(eq_1y.iloc[-1]) / float(eq_1y.iloc[0])) ** (1.0 / yrs_1y)) - 1.0) * 100.0
    else:
        cagr_1y = cagr_full

    # Max Drawdown (negativo, consistente con BacktestEngine)
    cum_max = eq.cummax()
    dd = (eq - cum_max) / cum_max
    max_dd = float(dd.min() * 100.0) if not dd.empty else 0.0

    # Sharpe anualizado (ajustado a frecuencia promedio de muestras)
    step_ret = eq.pct_change().dropna()
    periods_per_year = (len(step_ret) / years_covered) if years_covered > 0 else 252.0
    std = float(step_ret.std()) if len(step_ret) > 1 else 0.0
    sharpe = float((step_ret.mean() / std) * np.sqrt(periods_per_year)) if std > 0 else 0.0

    # Downsample suave a ~180 puntos para la respuesta JSON
    step = max(1, len(eq) // 180)
    sampled_idx = list(range(0, len(eq), step))
    if sampled_idx[-1] != len(eq) - 1:
        sampled_idx.append(len(eq) - 1)
    curve_out = [
        {"date": str(eq.index[i].date()), "value": round(float(eq.iloc[i]), 2)}
        for i in sampled_idx
    ]

    proxy_pct = round(proxy_weight_accum * 100.0, 2)
    return {
        "cagr_1y": round(cagr_1y, 2),
        "cagr_5y": round(cagr_full, 2),
        "max_drawdown": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 2),
        "metrics_as_of": str(dates[-1].date()),
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "years_covered": round(years_covered, 2),
        "proxy_vol_mult": float(proxy_vol_mult),
        "proxy_weight_pct": proxy_pct,
        "real_weight_pct": round(100.0 - proxy_pct, 2),
        "strategies": per_strategy_summary,
        "equity_curve": curve_out,
    }
