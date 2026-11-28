"""
Cierre de posiciones al desvincular un broker.

Durante la sesión (entre la apertura y el corte de envío antes del cierre) el usuario puede pedir que
la app cierre todas las posiciones que gestiona en esa cuenta: se crea un RebalanceRun manual con un
Target por (manga, instrumento) y delta = -qty, se netea en OrderIntents y se despacha con el
OrderDispatcher normal, así los fills se atribuyen a cada manga como en cualquier rebalanceo.
Fuera de horario no se envía nada: el usuario recibe la lista y decide en su broker.
"""
import logging
from collections import defaultdict
from decimal import Decimal

from django.db.models import Q
from django.utils import timezone

from core.market_time import get_decision_window, get_market_hours, get_ny_now

logger = logging.getLogger(__name__)


def close_window_status(now=None) -> dict:
    """¿Se pueden enviar órdenes de cierre ahora? Mercado abierto y antes del corte de envío."""
    now = now or get_ny_now()
    hours = get_market_hours(now.date())
    window = get_decision_window(now.date())
    if not hours or not window:
        return {"market_open": False, "can_close_now": False, "reason": "Hoy no hay sesión en NYSE."}
    market_open, market_close = hours
    cutoff = window[1]
    if now < market_open:
        reason = f"El mercado aún no abre (abre a las {market_open.strftime('%H:%M')} NY)."
    elif now > cutoff:
        reason = f"El mercado ya cerró o pasó el corte de envío ({cutoff.strftime('%H:%M')} NY)."
    else:
        return {"market_open": True, "can_close_now": True, "reason": "",
                "cutoff": cutoff.isoformat(), "market_close": market_close.isoformat()}
    return {"market_open": market_open <= now <= market_close, "can_close_now": False, "reason": reason}


def positions_for_accounts(portfolio, accounts):
    """Posiciones lógicas abiertas de esas cuentas (y las sin cuenta, que se operan en la activa)."""
    from apps.accounting.models import LogicalPosition

    return list(
        LogicalPosition.objects.filter(portfolio=portfolio)
        .filter(Q(broker_account__in=accounts) | Q(broker_account__isnull=True))
        .exclude(qty=0)
        .select_related("instrument", "strategy", "broker_account")
        .order_by("instrument__symbol", "strategy_id")
    )


def serialize_positions(positions) -> list:
    rows = defaultdict(lambda: Decimal("0"))
    for p in positions:
        rows[p.instrument.symbol] += p.qty
    return [{"instrument": sym, "qty": str(qty)} for sym, qty in sorted(rows.items()) if qty != 0]


def close_all_positions(portfolio, accounts) -> dict:
    """
    Envía las órdenes para cerrar todas las posiciones lógicas de las cuentas. Debe llamarse con las
    cuentas todavía activas (el dispatcher rechaza cuentas desvinculadas). Devuelve el run y un
    resumen por orden; los errores de envío no abortan las demás órdenes.
    """
    from apps.accounting.services import portfolio_equity
    from apps.trading.execution import OrderDispatcher
    from apps.trading.models import OrderIntent, RebalanceRun, Target

    positions = positions_for_accounts(portfolio, accounts)
    if not positions:
        return {"run_id": None, "orders": [], "errors": []}

    default_account = accounts[0]
    run = RebalanceRun.objects.create(
        portfolio=portfolio, trigger="manual", as_of=timezone.now(), status="executing",
        equity_base=portfolio_equity(portfolio)["equity"],
        decisions={"reason": "close_on_disconnect"},
    )
    netted = defaultdict(lambda: Decimal("0"))
    instruments = {}
    for pos in positions:
        account = pos.broker_account or default_account
        Target.objects.create(
            run=run, strategy=pos.strategy, instrument=pos.instrument, broker_account=account,
            sleeve_capital=Decimal("0"), target_qty=Decimal("0"), current_qty=pos.qty,
            delta_qty=-pos.qty, reason="close_on_disconnect",
        )
        if pos.broker_account_id is None and not type(pos).objects.filter(
            portfolio=portfolio, broker_account=account, strategy=pos.strategy, instrument=pos.instrument,
        ).exists():
            # El fill se atribuye por (instrumento, cuenta del Target): la posición pasa a esa cuenta.
            pos.broker_account = account
            pos.save(update_fields=["broker_account", "updated_at"])
        netted[(account.id, pos.instrument_id)] += -pos.qty
        instruments[(account.id, pos.instrument_id)] = (account, pos.instrument)

    intents = []
    for key, qty in netted.items():
        if qty == 0:
            continue
        account, instrument = instruments[key]
        intents.append(OrderIntent.objects.create(
            run=run, broker_account=account, instrument=instrument, net_delta_qty=qty,
            idempotency_key=f"close_{run.id}_{account.id}_{instrument.id}",
        ))

    dispatcher = OrderDispatcher()
    orders, errors = [], []
    for intent in sorted(intents, key=lambda i: i.net_delta_qty):  # ventas primero
        try:
            order = dispatcher.dispatch_intent(intent)
            orders.append({"instrument": intent.instrument.symbol, "side": order.side,
                           "qty": str(order.qty), "status": order.status})
            if order.status == "rejected":
                errors.append(f"{intent.instrument.symbol}: orden rechazada por el broker")
        except Exception as e:
            logger.error(f"No se pudo enviar el cierre de {intent.instrument.symbol}: {e}")
            errors.append(f"{intent.instrument.symbol}: {e}")

    run.refresh_from_db(fields=["status"])
    if run.status == "executing":
        run.status = "failed" if errors and not orders else "done"
        run.save(update_fields=["status"])
    return {"run_id": run.id, "orders": orders, "errors": errors}
