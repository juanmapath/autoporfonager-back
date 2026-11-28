import logging

from celery import shared_task

from apps.trading.guards import skip_if_not_trading_day

logger = logging.getLogger(__name__)


def run_broker_health_check() -> dict:
    """
    Ping a cada cuenta Alpaca activa. Las que fallan (key revocada, cuenta de otra persona, cuenta
    cerrada o bloqueada, Alpaca sin responder) quedan marcadas en `order_policy["health"]` para el
    front y se avisan por Telegram con lo que tiene que hacer el usuario.
    """
    from apps.brokers.models import BrokerAccount
    from apps.brokers.services import check_broker_health
    from apps.notifications.telegram import send_to_telegram

    accounts = BrokerAccount.objects.filter(
        provider="alpaca", trading_enabled=True, portfolio__status="active",
    ).select_related("portfolio", "credential")
    checked, failing = 0, []
    for account in accounts:
        checked += 1
        try:
            health = check_broker_health(account)
        except Exception as e:  # un fallo inesperado de una cuenta no debe saltarse las demás
            logger.error(f"Chequeo de broker falló para {account.display_name}: {e}")
            health = {"ok": False, "error": str(e), "action": "Error inesperado al verificar la cuenta."}
        if health.get("ok"):
            continue
        failing.append(account.id)
        send_to_telegram(
            f"🚨 [BROKER NO OPERABLE] Portafolio: {account.portfolio.name}. Broker: {account.display_name}.\n"
            f"Problema: {health.get('error')}\n"
            f"Qué hacer: {health.get('action')}\n"
            "Mientras no se resuelva, el portafolio no operará hoy."
        )
    return {"checked": checked, "failing": failing}


@shared_task(name="broker_health_check", queue="execution")
@skip_if_not_trading_day("broker_health_check")
def broker_health_check():
    """Chequeo de inicio de jornada (09:00 NY): ¿responde el broker y deja operar la cuenta?"""
    result = run_broker_health_check()
    return f"Checked {result['checked']} broker accounts, {len(result['failing'])} failing"
