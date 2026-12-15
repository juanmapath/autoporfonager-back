"""
Cambios de pesos de estrategias (Allocation.target_weight) y cuándo se aplican.

Modos (`apply_at`):
  - "next_session": se escribe en `Allocation` al guardar. El allocator detecta el cambio
    (`updated_at` posterior al run anterior) y reajusta las mangas en la próxima sesión.
  - "next_rebalance": no se toca `Allocation`; se crea un `AllocationChange` pendiente que la
    orquestación aplica en la próxima fecha de rebalanceo del portafolio
    (`is_portfolio_rebalance_date`) o con un rebalanceo manual (`Portfolio.rebalance_pending`).
    Con frecuencia "never" no hay fecha de rebalanceo: este modo se rechaza.

Reglas:
  - Solo cuentan las filas cuyo peso difiere del peso vigente (0 si la asignación no existe o está
    deshabilitada). Un guardado sin cambios no toca nada y no dispara rebalanceos.
  - Un cambio nuevo para una estrategia con un cambio pendiente lo reemplaza (el anterior queda
    "superseded"), tanto si el nuevo es inmediato como si también es pendiente. Si el peso pedido
    coincide con el pendiente, no se hace nada.
  - La suma de pesos no puede pasar del 100% ni ahora ni una vez aplicados los pendientes.
"""
import logging
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from typing import Dict, Iterable, List, Optional, Tuple

from django.db import transaction
from django.utils import timezone

from apps.portfolios.models import Allocation, AllocationChange, Portfolio
from apps.strategies.models import Strategy
from core.market_time import NY_TZ, get_ny_now

logger = logging.getLogger(__name__)

APPLY_MODES = ("next_session", "next_rebalance")
MAX_TOTAL_WEIGHT = Decimal("1.0001")
WEIGHT_QUANTUM = Decimal("0.0001")


class AllocationChangeError(ValueError):
    """Petición de cambio de pesos inválida (se responde 400)."""


def _effective_weight(alloc: Optional[Allocation]) -> Decimal:
    if alloc is None or not alloc.enabled:
        return Decimal("0")
    return alloc.target_weight


def _parse_items(items: Iterable[dict]) -> Dict[int, Tuple[Decimal, Optional[int]]]:
    requested: Dict[int, Tuple[Decimal, Optional[int]]] = {}
    for item in items or []:
        try:
            sid = int(item.get("strategy"))
            weight = Decimal(str(item.get("target_weight", 0))).quantize(WEIGHT_QUANTUM)
        except (TypeError, ValueError, InvalidOperation):
            raise AllocationChangeError(f"Asignación inválida: {item!r}")
        if weight < 0 or weight > 1:
            raise AllocationChangeError(f"El peso de la estrategia {sid} debe estar entre 0 y 1 (recibido {weight}).")
        requested[sid] = (weight, item.get("broker_account") or None)
    unknown = set(requested) - set(Strategy.objects.filter(id__in=requested).values_list("id", flat=True))
    if unknown:
        raise AllocationChangeError(f"Estrategias inexistentes: {sorted(unknown)}")
    return requested


def pending_changes(portfolio: Portfolio):
    return portfolio.allocation_changes.filter(status="pending").select_related("strategy").order_by("created_at")


def _first_open_day(portfolio: Portfolio, today: Optional[date] = None) -> date:
    """Hoy, o mañana si el run programado de hoy ya se creó (los cambios ya no entran hoy)."""
    from apps.trading.models import RebalanceRun

    today = today or get_ny_now().date()
    if RebalanceRun.objects.filter(
        portfolio=portfolio, trigger="scheduled", as_of__date=today,
        status__in=["planned", "executing", "done"],
    ).exists():
        return today + timedelta(days=1)
    return today


def next_session_date(portfolio: Portfolio, today: Optional[date] = None) -> date:
    """Sesión en la que se aplicaría un cambio "next_session"."""
    from apps.trading.rebalance_policy import next_trading_day
    return next_trading_day(_first_open_day(portfolio, today))


def estimated_apply_date(portfolio: Portfolio, today: Optional[date] = None) -> Tuple[Optional[date], str]:
    """
    Fecha (NY) en la que la orquestación aplicaría los cambios pendientes y el motivo:
      "manual_rebalance"          -> hay un rebalanceo manual pedido: la próxima sesión.
      "portfolio_rebalance"       -> próxima fecha de rebalanceo del portafolio.
      "manual_rebalance_required" -> frecuencia "never": solo con un rebalanceo manual (fecha None).
    Si el run programado de hoy ya se creó, hoy ya no cuenta.
    """
    from apps.trading.rebalance_policy import next_portfolio_rebalance_date, next_trading_day

    start = _first_open_day(portfolio, today)
    if portfolio.rebalance_pending:
        return next_trading_day(start), "manual_rebalance"
    nxt = next_portfolio_rebalance_date(portfolio, start)
    if nxt is None:
        return None, "manual_rebalance_required"
    return nxt, "portfolio_rebalance"


def _effective_at(apply_date: Optional[date]) -> datetime:
    if apply_date is None:
        return timezone.now()
    return datetime.combine(apply_date, time(16, 0), tzinfo=NY_TZ)


def _resolve_request(portfolio: Portfolio, items: Iterable[dict], apply_at: str) -> dict:
    """Valida la petición y separa lo que cambia; no escribe nada."""
    if apply_at not in APPLY_MODES:
        raise AllocationChangeError(f"apply_at debe ser uno de {APPLY_MODES} (recibido {apply_at!r}).")
    if apply_at == "next_rebalance" and portfolio.rebalance_frequency == "never":
        raise AllocationChangeError(
            "El portafolio no tiene fecha de rebalanceo (frecuencia 'never'): usa apply_at='next_session' "
            "o cambia la frecuencia de rebalanceo."
        )

    requested = _parse_items(items)
    current = {a.strategy_id: a for a in portfolio.allocations.all()}
    pending = {c.strategy_id: c for c in pending_changes(portfolio)}

    changed: Dict[int, Tuple[Decimal, Optional[int]]] = {}
    broker_only: Dict[int, int] = {}
    for sid, (weight, broker_id) in requested.items():
        alloc = current.get(sid)
        if weight == _effective_weight(alloc):
            if alloc is not None and broker_id and alloc.broker_account_id != int(broker_id):
                broker_only[sid] = int(broker_id)
            continue
        if apply_at == "next_rebalance" and sid in pending and pending[sid].new_weight == weight:
            continue
        changed[sid] = (weight, broker_id)

    # Validación: pesos vigentes tras guardar y pesos una vez aplicados los pendientes.
    now_state = {sid: _effective_weight(a) for sid, a in current.items()}
    if apply_at == "next_session":
        now_state.update({sid: w for sid, (w, _) in changed.items()})
    future_state = dict(now_state)
    future_state.update({sid: c.new_weight for sid, c in pending.items() if sid not in changed})
    future_state.update({sid: w for sid, (w, _) in changed.items()})
    for label, state in (("", now_state), (" una vez aplicados los cambios pendientes", future_state)):
        total = sum(state.values(), Decimal("0"))
        if total > MAX_TOTAL_WEIGHT:
            raise AllocationChangeError(f"Total weight cannot exceed 100% (got {total * 100}%){label}")
    return {
        "changed": changed, "broker_only": broker_only, "current": current, "pending": pending,
        "now_state": now_state, "future_state": future_state,
    }


def save_allocations(portfolio: Portfolio, items: Iterable[dict], apply_at: str = "next_session",
                     source: str = "user") -> dict:
    """Aplica (next_session) o deja pendientes (next_rebalance) solo los pesos que cambian."""
    apply_at = apply_at or "next_session"
    resolved = _resolve_request(portfolio, items, apply_at)
    changed, broker_only = resolved["changed"], resolved["broker_only"]
    current, pending = resolved["current"], resolved["pending"]

    now = timezone.now()
    created: List[AllocationChange] = []
    apply_date = None
    if apply_at == "next_rebalance" and changed:
        apply_date, _ = estimated_apply_date(portfolio)
    active_broker = portfolio.broker_accounts.filter(trading_enabled=True).first()

    with transaction.atomic():
        for sid, broker_id in broker_only.items():
            # Sin cambio de peso: se actualiza sin tocar updated_at, para no disparar un reajuste.
            Allocation.objects.filter(portfolio=portfolio, strategy_id=sid).update(broker_account_id=broker_id)

        for sid, (weight, broker_id) in changed.items():
            previous = pending.get(sid)
            if previous is not None:
                previous.status = "superseded"
                previous.resolved_at = now
                previous.save(update_fields=["status", "resolved_at", "updated_at"])

            old_weight = _effective_weight(current.get(sid))
            if apply_at == "next_session":
                Allocation.objects.update_or_create(
                    portfolio=portfolio, strategy_id=sid,
                    defaults={
                        "target_weight": weight,
                        "enabled": weight > 0,
                        "broker_account_id": broker_id or (active_broker.id if active_broker else None),
                    },
                )
                created.append(AllocationChange.objects.create(
                    portfolio=portfolio, strategy_id=sid, old_weight=old_weight, new_weight=weight,
                    source=source, apply_mode="next_session", status="applied", applied=True,
                    effective_at=now, resolved_at=now,
                ))
            else:
                created.append(AllocationChange.objects.create(
                    portfolio=portfolio, strategy_id=sid, old_weight=old_weight, new_weight=weight,
                    source=source, apply_mode="next_rebalance", status="pending", applied=False,
                    effective_at=_effective_at(apply_date),
                ))

    return {"apply_at": apply_at, "changed": len(changed), "changes": created}


def preview_allocation_change(portfolio: Portfolio, items: Iterable[dict], apply_at: str = "next_session",
                              rebalance_frequency: Optional[str] = None) -> dict:
    """
    Qué pasaría al guardar: qué estrategias se recortan, cuáles reciben capital, cuánto queda sin
    fondear y en qué fecha. No escribe nada. `rebalance_frequency` permite evaluar una frecuencia
    aún no guardada (solo en memoria).
    """
    apply_at = apply_at or "next_session"
    if rebalance_frequency:
        portfolio.rebalance_frequency = rebalance_frequency
    resolved = _resolve_request(portfolio, items, apply_at)
    current_w = {sid: _effective_weight(a) for sid, a in resolved["current"].items()}
    if apply_at == "next_session":
        final_w = resolved["now_state"]
        apply_date, trigger = next_session_date(portfolio), "next_session"
    else:
        final_w = resolved["future_state"]
        apply_date, trigger = estimated_apply_date(portfolio)
    plan = build_change_plan(portfolio, current_w, final_w, apply_date, trigger)
    plan["apply_at"] = apply_at
    plan["changed"] = len(resolved["changed"])
    return plan


def pending_changes_plan(portfolio: Portfolio) -> Optional[dict]:
    """Plan estimado de los cambios pendientes (None si no hay)."""
    changes = list(pending_changes(portfolio))
    if not changes:
        return None
    current_w = {a.strategy_id: _effective_weight(a) for a in portfolio.allocations.all()}
    final_w = dict(current_w)
    final_w.update({c.strategy_id: c.new_weight for c in changes})
    apply_date, trigger = estimated_apply_date(portfolio)
    return build_change_plan(portfolio, current_w, final_w, apply_date, trigger)


def _money(x: Decimal) -> str:
    return f"${abs(x):,.0f}"


def _pct(w: Decimal) -> str:
    pct = w * 100
    return f"{pct:.0f}%" if pct == pct.to_integral_value() else f"{pct:.1f}%"


def _fmt_date(d: Optional[date]) -> str:
    return d.strftime("%d/%m/%Y") if d else ""


def build_change_plan(portfolio: Portfolio, current_w: Dict[int, Decimal], final_w: Dict[int, Decimal],
                      apply_date: Optional[date], trigger: str) -> dict:
    """
    Simula con los valores actuales de las mangas la misma decisión que tomará el allocator
    (`portfolio_rebalance_mode` + `plan_incremental_funding`) y la describe para el usuario.
    """
    from apps.accounting.services import portfolio_equity
    from apps.accounting.sleeves import has_sleeve_accounts, sleeve_values
    from apps.trading.rebalance_policy import (
        is_portfolio_rebalance_date, next_portfolio_rebalance_date, plan_incremental_funding,
        portfolio_rebalance_mode,
    )

    zero = Decimal("0")
    equity = portfolio_equity(portfolio, refresh=False)["equity"]
    targets = {sid: w for sid, w in final_w.items() if w > 0}
    changed = {sid for sid in set(current_w) | set(final_w) if final_w.get(sid, zero) != current_w.get(sid, zero)}
    names = dict(Strategy.objects.filter(id__in=set(current_w) | set(final_w)).values_list("id", "name"))
    sleeves = sleeve_values(portfolio) if has_sleeve_accounts(portfolio) else {}
    values = {sid: v["value"] for sid, v in sleeves.items()}

    if apply_date is None:
        when = "Sin fecha de rebalanceo (frecuencia «Solo por cambio de señal»): se aplicará con el próximo rebalanceo manual."
    elif trigger == "next_session":
        when = f"Los movimientos se harán en la sesión del {_fmt_date(apply_date)} (órdenes al cierre)."
    elif trigger == "manual_rebalance":
        when = f"Se aplicará con el rebalanceo manual pedido, en la sesión del {_fmt_date(apply_date)} (órdenes al cierre)."
    else:
        when = f"Los movimientos se harán en el rebalanceo del portafolio del {_fmt_date(apply_date)} (estimado, órdenes al cierre)."

    if not sleeves:
        mode, reason, transfers, shortfall = "initial", "initial", {sid: equity * w for sid, w in targets.items()}, {}
        plan_info = None
    else:
        removed = {sid for sid in changed if sid not in targets and values.get(sid, zero) != 0}
        fplan = plan_incremental_funding(equity, values, targets, changed & set(targets), removed)
        is_date = apply_date is not None and is_portfolio_rebalance_date(portfolio, apply_date)
        mode, reason = portfolio_rebalance_mode(
            portfolio, values, targets, equity, is_rebalance_date=is_date,
            changed_ids=(changed & set(targets)) | removed,
            force_rebalance=portfolio.rebalance_pending,
            funding_pending=bool(portfolio.pending_sleeve_funding),
            incremental_shortfall=bool(fplan.shortfall),
        )
        if mode == "full":
            transfers = {sid: (equity * w - values.get(sid, zero)).quantize(Decimal("0.01")) for sid, w in targets.items()}
            transfers = {sid: t for sid, t in transfers.items() if t != 0}
            shortfall = {}
        else:
            transfers, shortfall = fplan.transfers, fplan.shortfall
        plan_info = fplan

    resolves_on = None
    if shortfall:
        nxt_from = (apply_date + timedelta(days=1)) if apply_date else None
        resolves_on = next_portfolio_rebalance_date(portfolio, nxt_from) if nxt_from else None

    rows, messages = [], [when]
    if mode == "initial":
        messages.append("Primera asignación: cada estrategia recibe equity × su peso.")
    elif mode == "incremental":
        messages.append("Solo se mueve el capital de las estrategias que cambian; las demás no se tocan.")
    elif mode == "full":
        messages.append({
            "manual_rebalance": "Hay un rebalanceo manual pedido: se reajustarán TODAS las estrategias a su peso objetivo.",
            "funding_catch_up": "Ese día es fecha de rebalanceo del portafolio y hay capital por fondear: se reajustarán TODAS las estrategias a su peso objetivo.",
            "portfolio_band_exceeded": "Ese día es fecha de rebalanceo y alguna estrategia sin cambios está fuera de la banda: se reajustarán TODAS a su peso objetivo.",
            "allocation_change": "Se reajustarán TODAS las estrategias a su peso objetivo.",
        }.get(reason, "Se reajustarán TODAS las estrategias a su peso objetivo."))

    unchanged_names = []
    for sid in sorted(set(current_w) | set(final_w), key=lambda x: names.get(x, "")):
        old, new = current_w.get(sid, zero), final_w.get(sid, zero)
        if old == 0 and new == 0 and values.get(sid, zero) == 0:
            continue
        transfer = transfers.get(sid, zero)
        missing = shortfall.get(sid, zero)
        sleeve = sleeves.get(sid, {})
        if old == 0 and new > 0:
            action = "new"
        elif new == 0 and old > 0:
            action = "removed"
        elif new > old:
            action = "increase"
        elif new < old:
            action = "decrease"
        else:
            action = "rebalanced" if transfer != 0 else "unchanged"
        name = names.get(sid, str(sid))
        rows.append({
            "strategy_id": sid, "strategy_name": name, "action": action,
            "old_weight": float(old), "new_weight": float(new),
            "current_value": float(round(values.get(sid, zero), 2)),
            "target_value": float(round(equity * new, 2)),
            "transfer": float(transfer), "shortfall": float(missing),
        })
        if action == "unchanged":
            unchanged_names.append(name)
        elif action == "removed":
            liq = " se liquidan sus posiciones y" if sleeve.get("positions_value", zero) > 0 else ""
            messages.append(f"{name} (se elimina, {_pct(old)} → 0%):{liq} se liberan {_money(transfer)}.")
        elif action == "rebalanced":
            sign = "+" if transfer > 0 else "−"
            messages.append(f"{name}: se reajusta {sign}{_money(transfer)} a su peso ({_pct(new)}).")
        elif transfer < 0:
            messages.append(f"{name}: se recortan {_money(transfer)} ({_pct(old)} → {_pct(new)}).")
        elif transfer > 0 or missing > 0:
            label = "nueva, " if action == "new" else ""
            text = f"{name} ({label}{_pct(old)} → {_pct(new)}): recibe {_money(transfer)}."
            if missing > 0:
                later = (f"se completarán en el rebalanceo del portafolio del {_fmt_date(resolves_on)}"
                         if resolves_on else "se completarán con el próximo rebalanceo manual")
                text += f" Faltan {_money(missing)} por falta de caja disponible: {later}."
            messages.append(text)

    if mode == "incremental" and plan_info is not None:
        used_unassigned = max(plan_info.funded - plan_info.released, zero)
        if used_unassigned >= Decimal("1"):
            messages.append(f"Se usan {_money(used_unassigned)} de caja no asignada.")
        left = plan_info.released - plan_info.funded
        if left >= Decimal("1"):
            sweep = " (se invierte en T-bills, cash sweep activo)" if portfolio.cash_sweep_enabled else ""
            messages.append(f"Quedan {_money(left)} como caja no asignada{sweep}.")
    if unchanged_names and mode != "full":
        messages.append(f"Sin cambios, no se mueven: {', '.join(unchanged_names)}.")
    if mode != "initial":
        messages.append("Importes estimados con los valores actuales; se recalculan el día de la ejecución.")

    return {
        "mode": mode, "reason": reason,
        "apply_date": apply_date.isoformat() if apply_date else None,
        "apply_trigger": trigger,
        "equity": float(round(equity, 2)),
        "unassigned_cash": float(round(plan_info.unassigned_cash, 2)) if plan_info else None,
        "shortfall_total": float(sum(shortfall.values(), zero)),
        "shortfall_resolves_on": resolves_on.isoformat() if resolves_on else None,
        "sleeves": rows,
        "messages": messages,
    }


def apply_pending_allocation_changes(portfolio: Portfolio, as_of_date: date, force: bool = False) -> List[AllocationChange]:
    """
    Aplica los cambios pendientes si `as_of_date` es fecha de rebalanceo del portafolio o hay un
    rebalanceo manual pedido (`rebalance_pending` / `force`). Se llama antes de crear el allocator,
    que ve las asignaciones recién actualizadas y reajusta las mangas ese mismo día.
    """
    from apps.trading.rebalance_policy import is_portfolio_rebalance_date

    changes = list(pending_changes(portfolio))
    if not changes:
        return []
    if not (force or portfolio.rebalance_pending or is_portfolio_rebalance_date(portfolio, as_of_date)):
        return []

    current = {a.strategy_id: a for a in portfolio.allocations.all()}
    final = {sid: _effective_weight(a) for sid, a in current.items()}
    final.update({c.strategy_id: c.new_weight for c in changes})
    total = sum(final.values(), Decimal("0"))
    if total > MAX_TOTAL_WEIGHT:
        logger.error(
            f"Portfolio {portfolio.id}: los cambios pendientes sumarían {total * 100}% (>100%); no se aplican."
        )
        return []

    now = timezone.now()
    active_broker = portfolio.broker_accounts.filter(trading_enabled=True).first()
    with transaction.atomic():
        for c in changes:
            alloc = current.get(c.strategy_id)
            if alloc is not None:
                alloc.target_weight = c.new_weight
                alloc.enabled = c.new_weight > 0
                alloc.save(update_fields=["target_weight", "enabled", "updated_at"])
            elif c.new_weight > 0:
                Allocation.objects.create(
                    portfolio=portfolio, strategy_id=c.strategy_id, target_weight=c.new_weight, enabled=True,
                    broker_account_id=active_broker.id if active_broker else None,
                )
            c.status = "applied"
            c.applied = True
            c.resolved_at = now
            c.save(update_fields=["status", "applied", "resolved_at", "updated_at"])

        # Finalizar también pesos pendientes de Motores Inteligentes si aplica.
        for pba in portfolio.bundle_allocations.filter(pending_target_weight__isnull=False).select_related("bundle"):
            pba.target_weight = pba.pending_target_weight
            pba.enabled = pba.target_weight > 0
            pba.pending_target_weight = None
            pba.synced_bundle_version = pba.bundle.version
            pba.save(
                update_fields=[
                    "target_weight",
                    "enabled",
                    "pending_target_weight",
                    "synced_bundle_version",
                    "updated_at",
                ]
            )
    logger.info(f"Portfolio {portfolio.id}: aplicados {len(changes)} cambio(s) de peso pendientes ({as_of_date}).")
    return changes


def cancel_pending_changes(portfolio: Portfolio, ids: Optional[Iterable[int]] = None) -> int:
    """Cancela los cambios pendientes indicados (o todos si `ids` es None). Devuelve cuántos."""
    qs = portfolio.allocation_changes.filter(status="pending")
    if ids is not None:
        qs = qs.filter(id__in=list(ids))
    cancelled = qs.update(status="cancelled", resolved_at=timezone.now(), updated_at=timezone.now())
    if ids is None:
        portfolio.bundle_allocations.filter(pending_target_weight__isnull=False).update(
            pending_target_weight=None, updated_at=timezone.now()
        )
    return cancelled
