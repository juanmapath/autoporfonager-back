"""
Ciclo de vida de la conexión con el broker: desvincular sin perder contabilidad, fallar de forma
visible con una key revocada o una cuenta cerrada, y rotar la API key sin crear credenciales
huérfanas ni importar movimientos de otra cuenta.
"""
from datetime import datetime
from decimal import Decimal
from unittest.mock import patch

import pytest
from django.contrib.auth import get_user_model
from django.utils import timezone
from rest_framework.test import APIClient

from apps.accounting.models import LedgerEntry, LogicalPosition, SleeveCashEntry
from apps.brokers.models import BrokerAccount, BrokerCredential
from apps.instruments.models import Instrument
from apps.portfolios.models import Allocation, Portfolio
from apps.strategies.models import Strategy
from apps.trading import tasks
from apps.trading.execution import OrderDispatcher
from apps.trading.models import Order, OrderIntent, RebalanceRun
from core.market_time import NY_TZ

ACCOUNT_ID = "acc-111"
OTHER_ACCOUNT_ID = "acc-999"
TUESDAY_1557 = datetime(2026, 11, 24, 15, 57, tzinfo=NY_TZ)


def _ping(account_id=ACCOUNT_ID, value=12000.0, status="ACTIVE"):
    return {
        "success": True, "account_id": account_id, "account_number": "PA1", "status": status,
        "currency": "USD", "buying_power": value, "cash": value, "portfolio_value": value,
        "trading_blocked": False,
    }


def _setup(kind="live", env="live", with_position=True):
    User = get_user_model()
    n = User.objects.count()
    user = User.objects.create(email=f"b{n}@test.com", username=f"b{n}")
    port = Portfolio.objects.create(user=user, name=f"P{n}", kind=kind, paper_initial_capital=Decimal("10000"))
    cred = BrokerCredential.objects.create(user=user, provider="alpaca", environment=env)
    cred.set_secrets({"key_id": "PKOLD1111", "secret_key": "OLDSECRET", "environment": env})
    cred.save()
    account = BrokerAccount.objects.create(
        portfolio=port, credential=cred, provider="alpaca", environment=env, execution_mode="auto",
        display_name="Alpaca", broker_label="Alpaca", external_account_id=ACCOUNT_ID,
        managed_capital=Decimal("10000"),
    )
    strategy = Strategy.objects.create(name=f"Bot{n}", slug=f"bot-{n}")
    Allocation.objects.create(portfolio=port, strategy=strategy, target_weight=Decimal("1"), enabled=True,
                              broker_account=account)
    inst = Instrument.objects.create(symbol=f"SY{n}", name="X", asset_class="etf")
    if with_position:
        LogicalPosition.objects.create(portfolio=port, broker_account=account, strategy=strategy,
                                       instrument=inst, qty=Decimal("10"), avg_cost=Decimal("100"))
        LedgerEntry.objects.create(portfolio=port, broker_account=account, entry_type="deposit",
                                   amount=Decimal("500"), reference="alpaca:dep1")
        SleeveCashEntry.objects.create(portfolio=port, strategy=strategy, entry_type="trade",
                                       amount=Decimal("-1000"), effective_date=timezone.now().date())
    return port, account, strategy, inst


def _client(port):
    client = APIClient()
    client.force_authenticate(port.user)
    return client


def _intent(port, inst, account):
    run = RebalanceRun.objects.create(portfolio=port, trigger="scheduled", as_of=timezone.now(), status="executing")
    return OrderIntent.objects.create(run=run, instrument=inst, broker_account=account, net_delta_qty=Decimal("2"),
                                      idempotency_key=f"run_{run.id}_{inst.symbol}", status="pending")


# ---------- 1. Desvincular el broker ----------

@pytest.mark.django_db
def test_disconnect_with_open_positions_requires_confirmation():
    port, account, *_ = _setup()
    with patch("apps.notifications.telegram.send_to_telegram") as tg:
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/disconnect-broker/")

    assert res.status_code == 409
    assert res.data["code"] == "confirmation_required"
    assert res.data["open_positions"][0]["qty"] == "10.00000000"
    account.refresh_from_db()
    assert account.trading_enabled is True
    tg.assert_not_called()


@pytest.mark.django_db
def test_disconnect_deactivates_without_deleting_history_and_pauses_portfolio():
    port, account, *_ = _setup()
    cred_id = account.credential_id
    with patch("apps.notifications.telegram.send_to_telegram") as tg:
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/disconnect-broker/", {"confirm": True}, format="json")

    assert res.status_code == 200
    assert "seguirán abiertas" in res.data["warning"]
    assert res.data["portfolio"]["broker_accounts"] == []  # el front ya no la ve como conectada
    assert res.data["portfolio"]["trading_enabled"] is False
    tg.assert_called_once()

    account.refresh_from_db()
    port.refresh_from_db()
    assert account.trading_enabled is False
    assert account.order_policy["paused_portfolio"] is True
    cred = BrokerCredential.objects.get(pk=cred_id)
    assert cred.is_archived and cred.get_secrets() == {}
    assert cred.key_fingerprint == "1111"
    assert port.trading_enabled is False
    # El historial se conserva: posiciones lógicas, ledger y caja de las mangas siguen coherentes.
    assert LogicalPosition.objects.filter(broker_account=account, qty=Decimal("10")).exists()
    assert LedgerEntry.objects.filter(broker_account=account).count() == 1
    assert SleeveCashEntry.objects.filter(portfolio=port).count() == 1
    assert port.allocations.get().broker_account_id == account.id


@pytest.mark.django_db
def test_dispatch_refuses_disconnected_account_instead_of_paper():
    port, account, _, inst = _setup()
    from apps.brokers.services import disconnect_broker_account
    disconnect_broker_account(account)

    for target_account in (account, None):
        intent = _intent(port, inst, target_account)
        with patch("apps.trading.execution.send_to_telegram") as tg:
            with pytest.raises(RuntimeError, match="desvinculad"):
                OrderDispatcher().dispatch_intent(intent)
        tg.assert_called_once()
        intent.refresh_from_db()
        assert intent.status == "cancelled"
    assert not Order.objects.exists()


@pytest.mark.django_db
def test_orchestration_does_not_run_portfolio_with_disconnected_broker():
    port, account, *_ = _setup()
    from apps.brokers.services import disconnect_broker_account
    disconnect_broker_account(account)  # el usuario reactiva el portafolio sin reconectar

    with patch("apps.notifications.telegram.send_to_telegram") as tg, \
            patch.object(tasks.PortfolioAllocator, "generate_targets_and_intents") as gen:
        with pytest.raises(RuntimeError):
            tasks._orchestrate_portfolio_runs()

    gen.assert_not_called()
    run = RebalanceRun.objects.get(portfolio=port)
    assert run.status == "failed"
    assert "desvinculado" in run.decisions["failure_reason"]
    tg.assert_called_once()


@pytest.mark.django_db
def test_reconnecting_same_account_reactivates_record_and_resumes_portfolio():
    port, account, *_ = _setup()
    created_at = account.created_at
    with patch("apps.notifications.telegram.send_to_telegram"):
        _client(port).post(f"/api/v1/portfolios/{port.id}/disconnect-broker/", {"confirm": True}, format="json")

    with patch("apps.brokers.serializers.test_alpaca_credentials", return_value=_ping(value=15000.0)):
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/broker-accounts/", {
            "display_name": "Alpaca", "provider": "alpaca", "environment": "live",
            "api_key": "PKNEW2222", "secret_key": "NEWSECRET",
        }, format="json")

    assert res.status_code == 201
    assert res.data["id"] == account.id
    account.refresh_from_db()
    port.refresh_from_db()
    assert account.trading_enabled is True
    assert account.created_at == created_at
    assert account.credential.get_secrets()["key_id"] == "PKNEW2222"
    assert BrokerCredential.objects.filter(user=port.user).count() == 1
    assert port.trading_enabled is True
    assert port.paper_initial_capital == Decimal("10000")
    assert LogicalPosition.objects.filter(broker_account=account).count() == 1


# ---------- 2. Key revocada / cuenta cerrada ----------

@pytest.mark.django_db
@pytest.mark.parametrize("ping", [
    {"success": False, "error": "Error de autenticación Alpaca (401): unauthorized"},
    _ping(status="ACCOUNT_CLOSED"),
    _ping(account_id=OTHER_ACCOUNT_ID),
])
def test_orchestration_skips_day_when_live_sync_fails(ping):
    port, account, *_ = _setup()
    with patch("apps.brokers.services.test_alpaca_credentials", return_value=ping), \
            patch("apps.notifications.telegram.send_to_telegram") as tg, \
            patch.object(tasks.PortfolioAllocator, "generate_targets_and_intents") as gen:
        with pytest.raises(RuntimeError):
            tasks._orchestrate_portfolio_runs()

    gen.assert_not_called()
    run = RebalanceRun.objects.get(portfolio=port)
    assert run.status == "failed"
    assert "BrokerUnavailable" in run.decisions["failure_reason"]
    assert not run.intents.exists()
    tg.assert_called_once()
    assert "SIN OPERAR HOY" in tg.call_args[0][0]
    account.refresh_from_db()
    assert account.managed_capital == Decimal("10000")  # no se pisa con datos no fiables


@pytest.mark.django_db
def test_orchestration_sizes_on_fresh_equity_when_sync_succeeds():
    port, account, *_ = _setup()
    with patch("apps.brokers.services.test_alpaca_credentials", return_value=_ping(value=12345.0)), \
            patch("apps.brokers.services.get_alpaca_cash_activities", return_value=[]), \
            patch.object(tasks.PortfolioAllocator, "generate_targets_and_intents", return_value=[]):
        tasks._orchestrate_portfolio_runs()

    run = RebalanceRun.objects.get(portfolio=port)
    assert run.status == "done"
    assert run.equity_base == Decimal("12345.00")


@pytest.mark.django_db
def test_auto_account_without_credentials_fails_instead_of_mock_accepted():
    port, account, _, inst = _setup()
    account.credential.archive()
    intent = _intent(port, inst, account)

    with patch("apps.trading.execution.get_ny_now", return_value=TUESDAY_1557), \
            patch("apps.trading.execution.send_to_telegram") as tg, \
            patch("alpaca.trading.client.TradingClient") as client_cls:
        with pytest.raises(RuntimeError, match="credenciales"):
            OrderDispatcher().dispatch_intent(intent)

    client_cls.return_value.submit_order.assert_not_called()
    tg.assert_called_once()
    intent.refresh_from_db()
    assert intent.status == "cancelled"
    assert not Order.objects.exists()


@pytest.mark.django_db
def test_rejected_alpaca_order_sends_alert():
    port, account, _, inst = _setup()
    intent = _intent(port, inst, account)

    with patch("apps.trading.execution.get_ny_now", return_value=TUESDAY_1557), \
            patch("apps.trading.execution.send_to_telegram") as tg, \
            patch("alpaca.trading.client.TradingClient") as client_cls:
        client_cls.return_value.submit_order.side_effect = Exception("forbidden: account is closed")
        order = OrderDispatcher().dispatch_intent(intent)

    assert order.status == "rejected"
    tg.assert_called_once()
    assert "ORDEN RECHAZADA" in tg.call_args[0][0]
    assert "account is closed" in tg.call_args[0][0]


@pytest.mark.django_db
def test_position_reconciliation_alerts_on_broker_error_and_missing_credentials():
    port, account, *_ = _setup()
    port2, account2, *_ = _setup()
    account2.credential.archive()

    with patch("apps.notifications.telegram.send_to_telegram") as tg, \
            patch("alpaca.trading.client.TradingClient") as client_cls:
        client_cls.return_value.get_all_positions.side_effect = Exception("401 unauthorized")
        result = tasks.reconcile_positions_vs_broker()

    assert result.startswith("Checked 0")
    messages = [c[0][0] for c in tg.call_args_list]
    assert len(messages) == 2
    assert any("401 unauthorized" in m for m in messages)
    assert any("sin credenciales" in m for m in messages)


@pytest.mark.django_db
def test_fill_reconciliation_alerts_on_errors():
    port, account, _, inst = _setup()
    Order.objects.create(portfolio=port, broker_account=account, instrument=inst, client_order_id="c1",
                         broker_order_id="b1", source="broker", side="buy", qty=Decimal("1"), status="accepted")

    with patch("apps.notifications.telegram.send_to_telegram") as tg, \
            patch("alpaca.trading.client.TradingClient") as client_cls:
        client_cls.return_value.get_order_by_id.side_effect = Exception("401 unauthorized")
        tasks.reconcile_broker_fills()

    tg.assert_called_once()
    assert "c1" in tg.call_args[0][0] and "401 unauthorized" in tg.call_args[0][0]


# ---------- 3. Rotar la API key ----------

@pytest.mark.django_db
def test_rotate_key_replaces_credential_in_place_and_keeps_history():
    port, account, *_ = _setup()
    cred_id, created_at = account.credential_id, account.created_at

    with patch("apps.brokers.services.test_alpaca_credentials", return_value=_ping(value=13000.0)) as ping:
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/rotate-broker-key/",
                                 {"api_key": "PKNEW2222", "secret_key": "NEWSECRET"}, format="json")

    assert res.status_code == 200, res.data
    ping.assert_called_once_with("PKNEW2222", "NEWSECRET", "live")
    account.refresh_from_db()
    port.refresh_from_db()
    assert account.credential_id == cred_id
    assert account.credential.get_secrets()["key_id"] == "PKNEW2222"
    assert account.credential.key_fingerprint == "2222"
    assert BrokerCredential.objects.filter(user=port.user).count() == 1
    assert account.managed_capital == Decimal("13000")
    assert account.created_at == created_at
    assert port.paper_initial_capital == Decimal("10000")


@pytest.mark.django_db
def test_rotate_key_rejects_key_from_another_alpaca_account():
    port, account, *_ = _setup()
    with patch("apps.brokers.services.test_alpaca_credentials", return_value=_ping(account_id=OTHER_ACCOUNT_ID)):
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/rotate-broker-key/",
                                 {"api_key": "PKNEW2222", "secret_key": "NEWSECRET"}, format="json")

    assert res.status_code == 409
    assert res.data["code"] == "account_mismatch"
    account.refresh_from_db()
    assert account.credential.get_secrets()["key_id"] == "PKOLD1111"
    assert account.managed_capital == Decimal("10000")


@pytest.mark.django_db
def test_rotate_key_rejects_invalid_key():
    port, account, *_ = _setup()
    with patch("apps.brokers.services.test_alpaca_credentials",
               return_value={"success": False, "error": "Error de autenticación Alpaca (401)"}):
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/rotate-broker-key/",
                                 {"api_key": "PKBAD", "secret_key": "BAD"}, format="json")
    assert res.status_code == 400
    account.refresh_from_db()
    assert account.credential.get_secrets()["key_id"] == "PKOLD1111"


@pytest.mark.django_db
def test_relinking_same_account_does_not_orphan_credential_or_reset_initial_capital():
    port, account, *_ = _setup()
    with patch("apps.brokers.serializers.test_alpaca_credentials", return_value=_ping(value=20000.0)):
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/broker-accounts/", {
            "display_name": "Alpaca", "provider": "alpaca", "environment": "live",
            "api_key": "PKNEW2222", "secret_key": "NEWSECRET",
        }, format="json")

    assert res.status_code == 201
    port.refresh_from_db()
    assert BrokerCredential.objects.filter(user=port.user).count() == 1
    assert port.paper_initial_capital == Decimal("10000")
    assert BrokerAccount.objects.filter(portfolio=port).count() == 1


@pytest.mark.django_db
def test_linking_another_alpaca_account_requires_explicit_change_flow():
    port, account, *_ = _setup()
    body = {"display_name": "Alpaca 2", "provider": "alpaca", "environment": "live",
            "api_key": "PKNEW2222", "secret_key": "NEWSECRET"}
    with patch("apps.brokers.serializers.test_alpaca_credentials", return_value=_ping(account_id=OTHER_ACCOUNT_ID)):
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/broker-accounts/", body, format="json")
        assert res.status_code == 409
        account.refresh_from_db()
        assert account.external_account_id == ACCOUNT_ID
        assert account.credential.get_secrets()["key_id"] == "PKOLD1111"

        # Cambio explícito: con posiciones abiertas en la cuenta vieja se rechaza.
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/broker-accounts/",
                                 {**body, "change_account": True}, format="json")
        assert res.status_code == 400

        LogicalPosition.objects.filter(broker_account=account).update(qty=0)
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/broker-accounts/",
                                 {**body, "change_account": True}, format="json")

    assert res.status_code == 201
    account.refresh_from_db()
    port.refresh_from_db()
    new = BrokerAccount.objects.get(pk=res.data["id"])
    assert new.id != account.id and new.external_account_id == OTHER_ACCOUNT_ID
    assert account.trading_enabled is False and account.credential.is_archived
    assert new.credential_id != account.credential_id
    assert port.paper_initial_capital == Decimal("10000")
    assert port.allocations.get().broker_account_id == new.id
    # El historial de la cuenta vieja se conserva.
    assert LedgerEntry.objects.filter(broker_account=account).count() == 1


# ---------- 4. Chequeo de salud del broker al inicio de jornada ----------

@pytest.mark.django_db
@pytest.mark.parametrize("ping, problem", [
    ({"success": False, "error": "Error de autenticación Alpaca (401): unauthorized", "http_status": 401}, "invalid_key"),
    (_ping(status="ACCOUNT_CLOSED"), "account_blocked"),
    (_ping(account_id=OTHER_ACCOUNT_ID), "wrong_account"),
    ({"success": False, "error": "Tiempo de espera agotado"}, "unreachable"),
])
def test_health_check_flags_account_and_tells_user_what_to_do(ping, problem):
    from apps.brokers.tasks import run_broker_health_check
    port, account, *_ = _setup()
    with patch("apps.brokers.services.test_alpaca_credentials", return_value=ping), \
            patch("apps.notifications.telegram.send_to_telegram") as tg:
        result = run_broker_health_check()

    assert result == {"checked": 1, "failing": [account.id]}
    account.refresh_from_db()
    health = account.order_policy["health"]
    assert health["ok"] is False and health["problem"] == problem and health["action"]
    assert account.managed_capital == Decimal("10000")
    tg.assert_called_once()
    assert "BROKER NO OPERABLE" in tg.call_args[0][0] and health["action"] in tg.call_args[0][0]
    # El front lo ve en el portafolio.
    res = _client(port).get(f"/api/v1/portfolios/{port.id}/")
    assert res.data["broker_accounts"][0]["order_policy"]["health"]["problem"] == problem


@pytest.mark.django_db
def test_health_check_ok_refreshes_balance_without_alert():
    from apps.brokers.tasks import run_broker_health_check
    port, account, *_ = _setup()
    with patch("apps.brokers.services.test_alpaca_credentials", return_value=_ping(value=11111.0)), \
            patch("apps.notifications.telegram.send_to_telegram") as tg:
        assert run_broker_health_check() == {"checked": 1, "failing": []}
    tg.assert_not_called()
    account.refresh_from_db()
    assert account.order_policy["health"]["ok"] is True
    assert account.managed_capital == Decimal("11111")


@pytest.mark.django_db
def test_health_check_is_scheduled_at_start_of_day():
    import io
    from django.core.management import call_command
    from django_celery_beat.models import PeriodicTask
    from config.celery import app
    import apps.brokers.tasks  # noqa: F401  (registra la tarea)

    call_command("setup_botops_schedules", stdout=io.StringIO())
    task = PeriodicTask.objects.get(task="broker_health_check")
    assert (task.crontab.hour, task.crontab.minute) == ("09", "00")
    assert "broker_health_check" in app.tasks


# ---------- 5. Desvincular con cierre de posiciones ----------

TUESDAY_1100 = datetime(2026, 11, 24, 11, 0, tzinfo=NY_TZ)
TUESDAY_1700 = datetime(2026, 11, 24, 17, 0, tzinfo=NY_TZ)


@pytest.mark.django_db
@pytest.mark.parametrize("now, can_close", [(TUESDAY_1100, True), (TUESDAY_1700, False)])
def test_disconnect_preview_reports_positions_and_market_hours(now, can_close):
    port, account, _, inst = _setup()
    with patch("apps.brokers.closeout.get_ny_now", return_value=now):
        res = _client(port).get(f"/api/v1/portfolios/{port.id}/disconnect-broker/")
    assert res.status_code == 200
    assert res.data["open_positions"] == [{"instrument": inst.symbol, "qty": "10.00000000"}]
    assert res.data["can_close_now"] is can_close
    assert bool(res.data["close_unavailable_reason"]) is (not can_close)
    account.refresh_from_db()
    assert account.trading_enabled is True  # el GET no cambia nada


@pytest.mark.django_db
def test_close_positions_outside_market_hours_is_rejected():
    port, account, *_ = _setup()
    with patch("apps.brokers.closeout.get_ny_now", return_value=TUESDAY_1700):
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/disconnect-broker/",
                                 {"confirm": True, "close_positions": True}, format="json")
    assert res.status_code == 400
    assert res.data["code"] == "market_closed"
    account.refresh_from_db()
    assert account.trading_enabled is True
    assert not Order.objects.exists()


@pytest.mark.django_db
def test_close_positions_in_market_hours_sends_sell_orders_then_archives_key_after_fills():
    port, account, strategy, inst = _setup()
    submitted = []

    def submit(order_data):
        submitted.append(order_data)
        return type("R", (), {"id": "alp-1"})()

    with patch("apps.brokers.closeout.get_ny_now", return_value=TUESDAY_1100), \
            patch("apps.trading.execution.get_ny_now", return_value=TUESDAY_1100), \
            patch("apps.notifications.telegram.send_to_telegram"), \
            patch("alpaca.trading.client.TradingClient") as client_cls:
        client_cls.return_value.submit_order.side_effect = submit
        res = _client(port).post(f"/api/v1/portfolios/{port.id}/disconnect-broker/",
                                 {"confirm": True, "close_positions": True}, format="json")

    assert res.status_code == 200, res.data
    assert res.data["closed_positions"]["orders"] == [
        {"instrument": inst.symbol, "side": "sell", "qty": "10.00000000", "status": "accepted"}]
    assert len(submitted) == 1 and submitted[0].qty == 10.0
    order = Order.objects.get()
    assert order.side == "sell" and order.broker_order_id == "alp-1"
    account.refresh_from_db()
    port.refresh_from_db()
    assert account.trading_enabled is False and port.trading_enabled is False
    assert account.order_policy["archive_pending"] is True
    assert not account.credential.is_archived  # se necesita para conciliar el fill

    # Post-cierre: Alpaca reporta el fill, la posición lógica queda en 0 y la key se archiva.
    alp_order = type("O", (), {"status": "filled", "filled_qty": "10", "filled_avg_price": "105",
                               "filled_at": timezone.now()})()
    with patch("alpaca.trading.client.TradingClient") as client_cls, \
            patch("apps.notifications.telegram.send_to_telegram") as tg:
        client_cls.return_value.get_order_by_id.return_value = alp_order
        client_cls.return_value.get_account.return_value = type("A", (), {"equity": "10050"})()
        tasks.reconcile_broker_fills()

    tg.assert_not_called()
    pos = LogicalPosition.objects.get(broker_account=account, strategy=strategy, instrument=inst)
    assert pos.qty == 0 and pos.realized_pnl == Decimal("50.00")
    account.refresh_from_db()
    assert account.credential.is_archived
    assert "archive_pending" not in account.order_policy


# ---------- 5. Reanudar portafolio paper en simulador local y pausar/reanudar trading ----------

@pytest.mark.django_db
def test_paper_portfolio_with_disconnected_broker_can_switch_explicitly_to_local_simulator():
    from apps.marketdata.models import LatestQuote
    from apps.brokers.services import sync_broker_for_trading

    port, account, strategy, inst = _setup(kind="paper", env="paper", with_position=True)
    LatestQuote.objects.create(instrument=inst, price=Decimal("125.50"), timestamp=timezone.now())

    with patch("apps.notifications.telegram.send_to_telegram"):
        res = _client(port).post(
            f"/api/v1/portfolios/{port.id}/disconnect-broker/", {"confirm": True}, format="json"
        )
    assert res.status_code == 200
    assert res.data["portfolio"]["trading_enabled"] is False
    assert res.data["portfolio"]["has_disconnected_broker"] is True

    # Sin confirmación explícita de simulador local, devuelve 409.
    res_block = _client(port).post(
        f"/api/v1/portfolios/{port.id}/trading-state/", {"trading_enabled": True}, format="json"
    )
    assert res_block.status_code == 409
    assert res_block.data["code"] == "local_simulator_confirmation_required"

    # Con use_local_simulator=True reactiva en simulador local y desasocia allocations y posiciones abiertas.
    res_ok = _client(port).post(
        f"/api/v1/portfolios/{port.id}/trading-state/",
        {"trading_enabled": True, "use_local_simulator": True},
        format="json",
    )
    assert res_ok.status_code == 200
    assert res_ok.data["portfolio"]["trading_enabled"] is True
    assert res_ok.data["portfolio"]["has_disconnected_broker"] is False

    port.refresh_from_db()
    assert port.allocations.get().broker_account is None
    assert LogicalPosition.objects.filter(portfolio=port, broker_account=None, qty=Decimal("10")).exists()
    assert sync_broker_for_trading(port) == {}

    # El dispatcher ejecuta en modo simulated_paper usando LatestQuote.
    intent = _intent(port, inst, None)
    order = OrderDispatcher().dispatch_intent(intent)
    assert order.source == "simulated_paper"
    assert order.status == "filled"
    assert order.fills.get().fill_price == Decimal("125.50")


@pytest.mark.django_db
def test_live_portfolio_cannot_resume_without_active_broker():
    port, account, *_ = _setup(kind="live", env="live", with_position=False)
    with patch("apps.notifications.telegram.send_to_telegram"):
        _client(port).post(f"/api/v1/portfolios/{port.id}/disconnect-broker/", format="json")

    res = _client(port).post(
        f"/api/v1/portfolios/{port.id}/trading-state/",
        {"trading_enabled": True, "use_local_simulator": True},
        format="json",
    )
    assert res.status_code == 400
    port.refresh_from_db()
    assert port.trading_enabled is False


@pytest.mark.django_db
def test_pure_paper_portfolio_pause_and_resume():
    User = get_user_model()
    user = User.objects.create(email="purepaper@test.com", username="purepaper")
    port = Portfolio.objects.create(
        user=user, name="PurePaper", kind="paper", trading_enabled=False, paper_initial_capital=Decimal("10000"),
    )

    res_on = _client(port).post(
        f"/api/v1/portfolios/{port.id}/trading-state/", {"trading_enabled": True}, format="json"
    )
    assert res_on.status_code == 200
    assert res_on.data["portfolio"]["trading_enabled"] is True
    assert res_on.data["portfolio"]["has_disconnected_broker"] is False

    res_off = _client(port).post(
        f"/api/v1/portfolios/{port.id}/trading-state/", {"trading_enabled": False}, format="json"
    )
    assert res_off.status_code == 200
    assert res_off.data["portfolio"]["trading_enabled"] is False
