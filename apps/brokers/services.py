import logging
from datetime import date, timedelta
from decimal import Decimal

from apps.brokers.models import BrokerAccount
from core.market_time import NY_TZ
from apps.brokers.providers.alpaca import (
    get_alpaca_cash_activities, test_alpaca_credentials, DIVIDEND_ACTIVITY_TYPES,
)

logger = logging.getLogger(__name__)

# Estados de cuenta Alpaca con los que se puede operar (el resto: cerrada, bloqueada, en alta...).
ALPACA_ACTIVE_STATUSES = ("ACTIVE",)


class BrokerUnavailable(Exception):
    """La cuenta del broker no se puede usar hoy (key revocada, cuenta cerrada, desvinculada...)."""


class BrokerAccountMismatch(Exception):
    """La API key pertenece a otra cuenta del broker distinta de la vinculada."""


def has_usable_credential(account: BrokerAccount) -> bool:
    if not account.credential or account.credential.is_archived:
        return False
    key, secret, _ = _alpaca_keys(account)
    return bool(key and secret)


def _alpaca_keys(account: BrokerAccount):
    secrets = account.credential.get_secrets()
    return (
        secrets.get("key_id") or secrets.get("api_key"),
        secrets.get("secret_key") or secrets.get("secret"),
        secrets.get("environment", account.environment),
    )


def sync_alpaca_balance(account: BrokerAccount) -> dict:
    """
    Refresca equity, cash y buying power de una cuenta Alpaca en `managed_capital` / `order_policy`.
    Devuelve el resultado del ping a Alpaca (con `success`).
    """
    if account.provider != "alpaca":
        return {"success": False, "error": "La cuenta no es Alpaca."}
    if not has_usable_credential(account):
        res = {"success": False, "error": "La cuenta no tiene credenciales de Alpaca.", "problem": "no_credentials"}
        record_broker_health(account, res)
        return res

    res = test_alpaca_credentials(*_alpaca_keys(account))
    code, message = diagnose_alpaca_ping(account, res)
    if code:
        res = {**res, "success": False, "error": message, "problem": code}
        logger.error(f"No se pudo sincronizar el saldo de {account.display_name}: {message}")
        record_broker_health(account, res)
        return res

    _store_balance(account, res)
    return res


# Qué tiene que hacer el usuario según el problema detectado con el broker.
BROKER_PROBLEM_ACTIONS = {
    "invalid_key": "La API key fue revocada o no es válida: rota la API key desde la app.",
    "wrong_account": "La API key es de otra cuenta Alpaca: rota la key con una de la cuenta vinculada.",
    "account_blocked": "Alpaca no deja operar la cuenta: revisa en Alpaca su estado (cerrada, bloqueada o restringida).",
    "unreachable": "Alpaca no responde: se reintentará; si persiste, revisa el estado de Alpaca.",
    "no_credentials": "La cuenta no tiene API key guardada: vuelve a vincularla o rota la key.",
}


def diagnose_alpaca_ping(account: BrokerAccount, ping: dict):
    """(código, mensaje) del problema que impide operar la cuenta, o ("", "") si está sana."""
    if not ping.get("success"):
        code = "invalid_key" if ping.get("http_status") in (401, 403) else "unreachable"
        return code, ping.get("error") or "Error de conexión con Alpaca."
    problem = alpaca_account_problem(account, ping)
    if not problem:
        return "", ""
    remote_id = ping.get("account_id") or ping.get("account_number") or ""
    mismatch = account.external_account_id and remote_id and remote_id != account.external_account_id
    return ("wrong_account" if mismatch else "account_blocked"), problem


def record_broker_health(account: BrokerAccount, res: dict):
    """
    Guarda en `order_policy["health"]` el último resultado del chequeo con el broker, para que el
    front muestre si hay que rotar la key o revisar la cuenta. No toca el saldo.
    """
    from django.utils import timezone

    code = res.get("problem", "") if not res.get("success") else ""
    health = {"ok": not code, "checked_at": timezone.now().isoformat()}
    if code:
        health.update({"problem": code, "error": res.get("error", ""), "action": BROKER_PROBLEM_ACTIONS.get(code, "")})
    account.order_policy = {**(account.order_policy or {}), "health": health}
    account.save(update_fields=["order_policy", "updated_at"])
    return health


def check_broker_health(account: BrokerAccount) -> dict:
    """
    Ping al broker (inicio de jornada): verifica que la key responde, que es de la cuenta vinculada y
    que la cuenta puede operar. Si está sana refresca el saldo. Devuelve `order_policy["health"]`.
    """
    res = sync_alpaca_balance(account)
    account.refresh_from_db(fields=["order_policy"])
    return (account.order_policy or {}).get("health") or record_broker_health(account, res)


def alpaca_account_problem(account: BrokerAccount, ping: dict) -> str:
    """
    Motivo por el que la respuesta de Alpaca no sirve para operar la cuenta vinculada, o "".
    Cubre la key de otra cuenta (p. ej. cambiada fuera de la app) y la cuenta cerrada o bloqueada.
    """
    remote_id = ping.get("account_id") or ping.get("account_number") or ""
    if account.external_account_id and remote_id and remote_id != account.external_account_id:
        return (f"La API key pertenece a otra cuenta Alpaca ({remote_id}); la vinculada es "
                f"{account.external_account_id}.")
    status = str(ping.get("status") or "").upper()
    if status and status not in ALPACA_ACTIVE_STATUSES:
        return f"La cuenta Alpaca no está activa (estado {status})."
    if ping.get("trading_blocked"):
        return "La cuenta Alpaca tiene el trading bloqueado."
    return ""


def _store_balance(account: BrokerAccount, ping: dict):
    from django.utils import timezone

    account.managed_capital = Decimal(str(ping.get("portfolio_value") or ping.get("cash") or 0))
    account.order_policy = {
        "cash": ping.get("cash"),
        "buying_power": ping.get("buying_power"),
        "currency": ping.get("currency", "USD"),
        "status": ping.get("status"),
        "health": {"ok": True, "checked_at": timezone.now().isoformat()},
    }
    account.save(update_fields=["managed_capital", "order_policy", "updated_at"])


def set_account_credential(account: BrokerAccount, api_key: str, secret_key: str, environment: str):
    """
    Guarda la key en la credencial de la cuenta reemplazando la anterior en el mismo registro
    (no deja credenciales huérfanas). La crea si la cuenta no tenía.
    """
    from apps.brokers.models import BrokerCredential

    cred = account.credential
    if cred is None:
        cred = BrokerCredential(user=account.portfolio.user, provider=account.provider, auth_type="api_key")
    cred.environment = environment
    cred.set_secrets({"key_id": api_key, "secret_key": secret_key, "environment": environment})
    cred.save()
    if account.credential_id != cred.id:
        account.credential = cred
        account.save(update_fields=["credential", "updated_at"])
    return cred


def rotate_alpaca_credential(account: BrokerAccount, api_key: str, secret_key: str) -> dict:
    """
    Rota la API key de una cuenta Alpaca ya vinculada. La key nueva debe ser de la misma cuenta
    (`account_id` == `external_account_id`); si no, lanza BrokerAccountMismatch sin tocar nada.
    Reemplaza la credencial vieja, refresca el saldo y NO toca `paper_initial_capital` ni `created_at`
    (la importación de movimientos sigue contando desde la vinculación original).
    """
    api_key, secret_key = (api_key or "").strip(), (secret_key or "").strip()
    if account.provider != "alpaca":
        raise ValueError("Solo se pueden rotar keys de cuentas Alpaca.")
    if not api_key or not secret_key:
        raise ValueError("API Key ID y Secret Key son obligatorios.")

    ping = test_alpaca_credentials(api_key, secret_key, account.environment)
    if not ping.get("success"):
        raise ValueError(ping.get("error") or "Error de conexión con Alpaca.")

    remote_id = ping.get("account_id") or ping.get("account_number") or ""
    if not remote_id:
        raise ValueError("Alpaca no devolvió el id de la cuenta: no se puede verificar que la key sea de la misma cuenta.")
    if account.external_account_id and remote_id != account.external_account_id:
        raise BrokerAccountMismatch(
            f"La key pertenece a otra cuenta Alpaca ({remote_id}), no a la vinculada "
            f"({account.external_account_id}). Para cambiar de cuenta, vincula la nueva con change_account=true."
        )
    if not account.external_account_id:
        # Cuentas vinculadas sin guardar el id: se adopta el de la key validada.
        account.external_account_id = remote_id
        account.save(update_fields=["external_account_id", "updated_at"])

    set_account_credential(account, api_key, secret_key, account.environment)
    _store_balance(account, ping)
    logger.info(f"API key rotada para {account.display_name} (***{account.credential.key_fingerprint})")
    return ping


def disconnect_broker_account(account: BrokerAccount, archive_credential: bool = True):
    """
    Desvincula una cuenta SIN borrar su historial: deja de operar (`trading_enabled=False`) y archiva
    la credencial (borra los secretos, conserva registro y huella). Se conservan las posiciones
    lógicas, el ledger (depósitos, dividendos), las órdenes y las conciliaciones. Las posiciones
    reales en el broker siguen abiertas. Al volver a vincular la misma cuenta se reactiva este registro.

    Con `archive_credential=False` (se acaban de enviar órdenes de cierre) la key se conserva hasta que
    `reconcile_broker_fills` concilie esas órdenes, y entonces se archiva (`archive_pending`).
    """
    from django.utils import timezone

    account.trading_enabled = False
    policy = {**(account.order_policy or {}), "disconnected_at": timezone.now().isoformat()}
    if not archive_credential:
        policy["archive_pending"] = True
    account.order_policy = policy
    account.save(update_fields=["trading_enabled", "order_policy", "updated_at"])
    if archive_credential and account.credential and not account.credential.is_archived:
        account.credential.archive()


def archive_credentials_after_closeout() -> int:
    """Archiva la key de cuentas desvinculadas con cierre pendiente cuyas órdenes ya se conciliaron."""
    from apps.trading.models import Order

    archived = 0
    for account in BrokerAccount.objects.filter(trading_enabled=False).select_related("credential"):
        if not (account.order_policy or {}).get("archive_pending"):
            continue
        if Order.objects.filter(broker_account=account, source="broker",
                                status__in=["submitted", "accepted", "partially_filled"]).exists():
            continue
        if account.credential and not account.credential.is_archived:
            account.credential.archive()
        account.order_policy = {k: v for k, v in account.order_policy.items() if k != "archive_pending"}
        account.save(update_fields=["order_policy", "updated_at"])
        archived += 1
    return archived


def sync_alpaca_cash_flows(account: BrokerAccount) -> int:
    """
    Importa al ledger los depósitos y retiros de la cuenta Alpaca posteriores a su vinculación
    (los anteriores ya forman parte del capital inicial). Idempotente por id de actividad.
    Devuelve el número de movimientos nuevos.
    """
    from apps.accounting.models import EquitySnapshot, LedgerEntry

    if account.provider != "alpaca" or not has_usable_credential(account):
        return 0

    flows = LedgerEntry.objects.filter(broker_account=account, entry_type__in=["deposit", "withdrawal"])
    last = flows.exclude(effective_date=None).order_by("-effective_date").values_list("effective_date", flat=True).first()
    # Alpaca fecha las actividades en hora de Nueva York
    linked_on = account.created_at.astimezone(NY_TZ).date()
    # Se relee un margen de días por si Alpaca registra movimientos con fecha anterior a la última vista.
    after = max(linked_on, last - timedelta(days=5)) if last else linked_on
    after -= timedelta(days=1)  # `after` de Alpaca es exclusivo

    try:
        activities = get_alpaca_cash_activities(*_alpaca_keys(account), after=after)
    except Exception as e:
        logger.error(f"No se pudieron leer los movimientos de capital de {account.display_name}: {e}")
        return 0

    known = set(flows.values_list("reference", flat=True))
    # Alpaca fecha los movimientos (p. ej. ACATS) con el día de proceso, pero el saldo puede reflejarlos
    # más tarde. Si ya existe un snapshot de esa fecha o posterior, no incluía el efectivo (si no, este
    # movimiento ya estaría importado), así que se atribuye al día siguiente al último snapshot para que el
    # TWR lo neutralice en el mismo intervalo en que sube el equity.
    last_snapshot = (
        EquitySnapshot.objects.filter(portfolio=account.portfolio)
        .order_by("-date").values_list("date", flat=True).first()
    )
    created = 0
    for act in activities:
        ref = f"alpaca:{act.get('id')}"
        if ref in known or str(act.get("status", "")).lower() == "canceled":
            continue
        amount = Decimal(str(act.get("net_amount") or "0"))
        if amount == 0:
            continue
        effective = date.fromisoformat(str(act.get("date"))[:10])
        if effective < linked_on:
            continue
        if last_snapshot and effective <= last_snapshot:
            effective = last_snapshot + timedelta(days=1)
        LedgerEntry.objects.create(
            portfolio=account.portfolio,
            broker_account=account,
            entry_type="deposit" if amount > 0 else "withdrawal",
            amount=amount,
            reference=ref,
            effective_date=effective,
        )
        # El aporte entra a las mangas: depositos segun target_weight, retiros pro-rata.
        from apps.accounting.sleeves import allocate_cash_flow
        allocate_cash_flow(account.portfolio, amount, effective, ref)
        known.add(ref)
        created += 1

    if created:
        logger.info(f"{created} movimientos de capital importados para {account.display_name}")
    return created


def sync_alpaca_dividends(account: BrokerAccount) -> int:
    """
    Importa al ledger los dividendos (DIV) y retenciones (DIVNRA) de Alpaca. Son rendimiento: no se
    mezclan con los aportes de capital. Cada uno se atribuye a la(s) manga(s) que tienen el simbolo
    (pro-rata a su cantidad). Idempotente por id de actividad. Devuelve los movimientos nuevos.
    """
    from apps.accounting.dividends import record_dividend
    from apps.accounting.models import LedgerEntry, LogicalPosition

    if account.provider != "alpaca" or not has_usable_credential(account):
        return 0

    portfolio = account.portfolio
    known_qs = LedgerEntry.objects.filter(
        broker_account=account, entry_type__in=["dividend", "dividend_withholding"],
    )
    last = known_qs.exclude(effective_date=None).order_by("-effective_date").values_list("effective_date", flat=True).first()
    linked_on = account.created_at.astimezone(NY_TZ).date()
    after = (max(linked_on, last - timedelta(days=5)) if last else linked_on) - timedelta(days=1)

    try:
        activities = get_alpaca_cash_activities(*_alpaca_keys(account), after=after, activity_types=DIVIDEND_ACTIVITY_TYPES)
    except Exception as e:
        logger.error(f"No se pudieron leer los dividendos de {account.display_name}: {e}")
        return 0

    known = set(known_qs.values_list("reference", flat=True))
    created = 0
    for act in activities:
        ref = f"alpaca:{act.get('id')}"
        if ref in known or str(act.get("status", "")).lower() == "canceled":
            continue
        withholding = str(act.get("activity_type", "")).upper() == "DIVNRA"
        raw = Decimal(str(act.get("net_amount") or "0"))
        amount = -abs(raw) if withholding else abs(raw)
        effective = date.fromisoformat(str(act.get("date"))[:10])
        if amount == 0 or effective < linked_on:
            continue

        positions = list(LogicalPosition.objects.filter(
            portfolio=portfolio, instrument__symbol=act.get("symbol"), qty__gt=0,
        ))
        total_qty = sum((p.qty for p in positions), Decimal("0"))
        if not positions or total_qty <= 0:
            # Sin manga duena visible: queda en el ledger (el equity del broker ya lo incluye).
            if record_dividend(portfolio, None, amount, effective, ref, withholding, broker_account=account):
                created += 1
        else:
            for i, pos in enumerate(positions):
                share = amount * pos.qty / total_qty
                part_ref = ref if i == 0 else f"{ref}#{pos.strategy_id}"
                if record_dividend(portfolio, pos.strategy_id, share, effective, part_ref, withholding, broker_account=account) and i == 0:
                    created += 1
        known.add(ref)

    if created:
        logger.info(f"{created} dividendos importados para {account.display_name}")
    return created


def sync_alpaca_account(account: BrokerAccount) -> dict:
    """Saldo + movimientos de capital + dividendos. Devuelve el resultado del ping de saldo."""
    res = sync_alpaca_balance(account)
    if res.get("success"):
        res["new_cash_flows"] = sync_alpaca_cash_flows(account)
        res["new_dividends"] = sync_alpaca_dividends(account)
    return res


def has_blocking_disconnected_broker(portfolio) -> bool:
    """
    True si el portafolio tiene cuentas de broker desvinculadas y ninguna activa,
    salvo que sea un portafolio `paper` pasado explícitamente al simulador local.
    """
    if portfolio.broker_accounts.filter(trading_enabled=True).exists():
        return False
    disconnected = list(portfolio.broker_accounts.filter(trading_enabled=False))
    if not disconnected:
        return False
    if portfolio.kind == "paper" and all(
        (acc.order_policy or {}).get("detached_for_local_paper") for acc in disconnected
    ):
        return False
    return True


def enable_local_paper_mode(portfolio) -> None:
    """
    Reactiva un portafolio `paper` sin broker activo para operar en el simulador contable local.
    Conserva el historial de cuentas desvinculadas, pero desasocia las asignaciones y posiciones
    abiertas que apuntaban a cuentas desvinculadas para que el allocator y el dispatcher operen
    con precios de mercado locales (`LatestQuote`).
    """
    from django.db import transaction
    from apps.accounting.models import LogicalPosition

    if portfolio.kind != "paper":
        raise ValueError("Solo los portafolios paper pueden operar en el simulador local.")
    if portfolio.broker_accounts.filter(trading_enabled=True).exists():
        raise ValueError("El portafolio tiene un broker activo vinculado.")

    with transaction.atomic():
        disconnected = list(portfolio.broker_accounts.filter(trading_enabled=False))
        for acc in disconnected:
            acc.order_policy = {
                **(acc.order_policy or {}),
                "detached_for_local_paper": True,
                "paused_portfolio": False,
            }
            acc.save(update_fields=["order_policy", "updated_at"])

        if disconnected:
            portfolio.allocations.filter(broker_account__in=disconnected).update(broker_account=None)
            open_pos = (
                LogicalPosition.objects.select_for_update()
                .filter(portfolio=portfolio, broker_account__in=disconnected)
                .exclude(qty=0)
            )
            for pos in open_pos:
                existing_local = LogicalPosition.objects.filter(
                    portfolio=portfolio,
                    broker_account=None,
                    strategy=pos.strategy,
                    instrument=pos.instrument,
                ).first()
                if existing_local:
                    new_qty = existing_local.qty + pos.qty
                    if new_qty != 0:
                        existing_local.avg_cost = (
                            (existing_local.qty * existing_local.avg_cost) + (pos.qty * pos.avg_cost)
                        ) / new_qty
                    existing_local.qty = new_qty
                    existing_local.realized_pnl += pos.realized_pnl
                    existing_local.save(update_fields=["qty", "avg_cost", "realized_pnl", "updated_at"])
                    pos.qty = Decimal("0")
                    pos.realized_pnl = Decimal("0")
                    pos.save(update_fields=["qty", "realized_pnl", "updated_at"])
                else:
                    pos.broker_account = None
                    pos.save(update_fields=["broker_account", "updated_at"])

        if not portfolio.trading_enabled:
            portfolio.trading_enabled = True
            portfolio.save(update_fields=["trading_enabled"])


def sync_broker_for_trading(portfolio, broker=None) -> dict:
    """
    Sincroniza el broker antes de dimensionar el rebalanceo de hoy. Lanza BrokerUnavailable si el
    portafolio no puede operar con datos fiables:
    - tiene cuentas pero todas desvinculadas (no se cae en silencio a contabilidad paper), o
    - la cuenta Alpaca live/auto no sincroniza (key revocada, cuenta cerrada, key de otra cuenta):
      dimensionar con el último `managed_capital` sería operar con un equity viejo.
    Devuelve el resultado del sync ({} si no aplica).
    """
    if broker is None:
        broker = portfolio.broker_accounts.filter(trading_enabled=True).first()
    if broker is None:
        if has_blocking_disconnected_broker(portfolio):
            raise BrokerUnavailable("El broker del portafolio está desvinculado; vuelve a vincularlo para operar.")
        return {}
    if broker.provider != "alpaca":
        return {}
    res = sync_alpaca_account(broker)
    if not res.get("success") and (broker.execution_mode == "auto" or broker.environment == "live"):
        raise BrokerUnavailable(f"No se pudo sincronizar {broker.display_name} con Alpaca: {res.get('error')}")
    return res
