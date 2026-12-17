"""
End-to-end automated test suite for Fase 2: Motores Inteligentes Crypto 24/7 (CryptoBundle).
Verifies:
  - Admin CRUD, auto-versioning, and publish guards on /api/v1/ops/crypto-bundles/
  - Client black-box catalog (zero technical leakage) on /api/v1/crypto/bundles/
  - Client portfolio creation (paused initially), Plan limits, and strict prohibition of technical edits
  - Strict multi-tenant isolation across portfolios and Binance credentials
  - Controlled Admin propagation with dry_run preview, `closing_only` safe rotation, and `close_now` flatten
  - Client Pause/Activate vs immediate Emergency Kill Switch + CryptoBundleNavDaily tracking
"""
from datetime import timedelta
from decimal import Decimal
from unittest.mock import patch

import pytest
from django.contrib.auth import get_user_model
from django.utils import timezone
from rest_framework.test import APIClient

from apps.crypto_perps.bundles import record_crypto_bundle_nav_daily
from apps.crypto_perps.engine import run_8h_preclose_cycle_for_portfolio
from apps.crypto_perps.models import (
    CryptoBundle,
    CryptoBundleNavDaily,
    CryptoCredential,
    CryptoExchangeSymbol,
    CryptoPortfolio,
    CryptoPortfolioSymbol,
    CryptoTrade,
)
from apps.users.models import Plan
from tests.test_crypto_engine_and_api import _seed_trending_candles

User = get_user_model()

FORBIDDEN_BLACKBOX_KEYS = {
    "nominal_leverage",
    "sizing_mode",
    "target_annual_vol",
    "vol_lookback_bars",
    "max_asset_weight",
    "max_gross_leverage",
    "dd_scale_1",
    "dd_scale_2",
    "cold_start_max_age_bars",
    "cold_start_max_ext_atr",
    "strategy_code",
    "strategy_params",
    "symbols",
    "symbols_detail",
    "planned_weights",
}


def _create_exchange_symbols():
    btc = CryptoExchangeSymbol.objects.create(
        symbol="BTCUSDT", tier="CoreTrend", is_recommended=True,
        tick_size=Decimal("0.10"), step_size=Decimal("0.001"), min_qty=Decimal("0.001"), min_notional=Decimal("5"),
        last_mark_price=Decimal("65000.00"),
    )
    eth = CryptoExchangeSymbol.objects.create(
        symbol="ETHUSDT", tier="CoreTrend", is_recommended=True,
        tick_size=Decimal("0.01"), step_size=Decimal("0.001"), min_qty=Decimal("0.001"), min_notional=Decimal("5"),
        last_mark_price=Decimal("3200.00"),
    )
    sol = CryptoExchangeSymbol.objects.create(
        symbol="SOLUSDT", tier="CoreTrend", is_recommended=True,
        tick_size=Decimal("0.01"), step_size=Decimal("0.01"), min_qty=Decimal("0.01"), min_notional=Decimal("5"),
        last_mark_price=Decimal("150.00"),
    )
    avax = CryptoExchangeSymbol.objects.create(
        symbol="AVAXUSDT", tier="Satellite", is_recommended=False,
        tick_size=Decimal("0.01"), step_size=Decimal("0.1"), min_qty=Decimal("0.1"), min_notional=Decimal("5"),
        last_mark_price=Decimal("35.00"),
    )
    return btc, eth, sol, avax


@pytest.mark.django_db
def test_admin_crud_versioning_and_client_blackbox_catalog():
    staff = User.objects.create_user(email="staff_cb@test.com", username="staff_cb", password="pw", is_staff=True)
    client_user = User.objects.create_user(email="client_cb@test.com", username="client_cb", password="pw", is_staff=False)
    btc, eth, sol, _ = _create_exchange_symbols()

    api = APIClient()

    # Non-staff cannot access Admin Ops CryptoBundle endpoints
    api.force_authenticate(user=client_user)
    assert api.get("/api/v1/ops/crypto-bundles/").status_code == 403

    # Admin cannot publish a CryptoBundle with zero symbols
    api.force_authenticate(user=staff)
    bad_pub = api.post(
        "/api/v1/ops/crypto-bundles/",
        {"name": "Motor Vacío", "is_published": True, "symbol_ids": []},
        format="json",
    )
    assert bad_pub.status_code == 400

    # Admin creates a published CryptoBundle and an unpublished draft
    r_pub = api.post(
        "/api/v1/ops/crypto-bundles/",
        {
            "name": "Motor Crypto Tendencia",
            "short_description": "Captura tendencias 24/7 con control dinámico de volatilidad.",
            "category": "trend",
            "risk_level": "growth",
            "risk_score": 4,
            "is_active": True,
            "is_published": True,
            "cagr_1y": "68.40",
            "cagr_5y": "54.20",
            "max_drawdown": "-21.50",
            "sharpe_ratio": "1.85",
            "sizing_mode": "vol_target_dd",
            "nominal_leverage": 4,
            "target_annual_vol": "0.6000",
            "max_gross_leverage": "1.5000",
            "max_asset_weight": "0.3500",
            "dd_scale_1": "0.1500",
            "dd_scale_2": "0.2500",
            "symbol_ids": [btc.id, eth.id, sol.id],
        },
        format="json",
    )
    assert r_pub.status_code == 201, r_pub.data
    bundle_id = r_pub.data["id"]
    assert r_pub.data["version"] == 1
    assert len(r_pub.data["symbols_detail"]) == 3

    r_draft = api.post(
        "/api/v1/ops/crypto-bundles/",
        {"name": "Motor Interno Borrador", "is_published": False, "symbol_ids": [btc.id]},
        format="json",
    )
    assert r_draft.status_code == 201

    # Editing commercial copy ONLY does NOT bump version
    r_copy = api.patch(
        f"/api/v1/ops/crypto-bundles/{bundle_id}/",
        {"short_description": "Descripción comercial actualizada."},
        format="json",
    )
    assert r_copy.status_code == 200
    assert r_copy.data["version"] == 1

    # Editing technical risk config DOES bump version -> v2
    r_tech = api.patch(
        f"/api/v1/ops/crypto-bundles/{bundle_id}/",
        {"nominal_leverage": 5, "target_annual_vol": "0.6500"},
        format="json",
    )
    assert r_tech.status_code == 200
    assert r_tech.data["version"] == 2

    # Client fetches catalog -> sees ONLY published bundle and ZERO technical/symbol fields
    api.force_authenticate(user=client_user)
    cat = api.get("/api/v1/crypto/bundles/")
    assert cat.status_code == 200
    assert len(cat.data) == 1
    item = cat.data[0]
    assert item["name"] == "Motor Crypto Tendencia"
    assert item["cagr_1y"] == "68.40"
    assert FORBIDDEN_BLACKBOX_KEYS.isdisjoint(set(item.keys()))


@pytest.mark.django_db
def test_client_portfolio_creation_paused_default_plan_limits_and_blackbox_guards():
    client_a = User.objects.create_user(email="client_a@test.com", username="client_a", password="pw")
    client_b = User.objects.create_user(email="client_b@test.com", username="client_b", password="pw")
    btc, eth, sol, _ = _create_exchange_symbols()

    bundle = CryptoBundle.objects.create(
        slug="motor-tendencia",
        name="Motor Crypto Tendencia",
        is_active=True,
        is_published=True,
        sizing_mode="vol_target_dd",
        nominal_leverage=4,
        target_annual_vol=Decimal("0.5500"),
        max_gross_leverage=Decimal("1.6000"),
        max_asset_weight=Decimal("0.3500"),
        dd_scale_1=Decimal("0.1200"),
        dd_scale_2=Decimal("0.2200"),
        cold_start_max_age_bars=12,
        cold_start_max_ext_atr=Decimal("1.80"),
    )
    bundle.symbols.set([btc, eth, sol])

    api = APIClient()
    api.force_authenticate(user=client_a)

    # 1) Client prohibited from passing technical parameters on creation
    bad_create = api.post(
        "/api/v1/crypto/client/portfolios/",
        {
            "name": "Hack Leverage",
            "environment": "paper_live_data",
            "bundle_id": bundle.id,
            "nominal_leverage": 10,
        },
        format="json",
    )
    assert bad_create.status_code == 403

    # 2) Valid Paper creation -> starts paused (trading_enabled=False), copies bundle params & symbols internally
    r1 = api.post(
        "/api/v1/crypto/client/portfolios/",
        {
            "name": "Mi Crypto Paper 1",
            "environment": "paper_live_data",
            "bundle_id": bundle.id,
            "initial_capital_usdt": "2500",
        },
        format="json",
    )
    assert r1.status_code == 201, r1.data
    pid = r1.data["id"]
    assert r1.data["trading_enabled"] is False
    assert r1.data["management_mode"] == "managed_bundle"
    assert r1.data["open_positions"] == []
    assert FORBIDDEN_BLACKBOX_KEYS.isdisjoint(set(r1.data.keys()))

    db_port = CryptoPortfolio.objects.get(pk=pid)
    assert db_port.nominal_leverage == 4
    assert db_port.sizing_mode == "vol_target_dd"
    assert db_port.target_annual_vol == Decimal("0.5500")
    assert db_port.cold_start_max_age_bars == 12
    assert db_port.symbols.filter(status="active").count() == 3

    # 3) Client prohibited from patching technical params or accessing staff symbol management
    bad_patch = api.patch(
        f"/api/v1/crypto/client/portfolios/{pid}/",
        {"target_annual_vol": "0.9000"},
        format="json",
    )
    assert bad_patch.status_code == 403
    assert api.post(f"/api/v1/crypto/portfolios/{pid}/symbols/", {"symbol": "AVAXUSDT"}).status_code == 403

    # Client CAN toggle trading_enabled
    ok_patch = api.patch(
        f"/api/v1/crypto/client/portfolios/{pid}/",
        {"trading_enabled": True},
        format="json",
    )
    assert ok_patch.status_code == 200
    assert ok_patch.data["trading_enabled"] is True

    # 4) Default Plan allows 2 Paper portfolios -> 2nd succeeds, 3rd is rejected
    r2 = api.post(
        "/api/v1/crypto/client/portfolios/",
        {"name": "Mi Crypto Paper 2", "environment": "paper_live_data", "bundle_id": bundle.id},
        format="json",
    )
    assert r2.status_code == 201

    r3 = api.post(
        "/api/v1/crypto/client/portfolios/",
        {"name": "Mi Crypto Paper 3", "environment": "paper_live_data", "bundle_id": bundle.id},
        format="json",
    )
    assert r3.status_code == 400
    assert "máximo 2" in r3.data["error"]

    # 5) Multi-tenant isolation: Client B sees empty list and gets 404 on Client A's portfolio
    api.force_authenticate(user=client_b)
    assert api.get("/api/v1/crypto/client/portfolios/").data == []
    assert api.get(f"/api/v1/crypto/client/portfolios/{pid}/").status_code == 404
    assert api.patch(f"/api/v1/crypto/client/portfolios/{pid}/", {"trading_enabled": False}, format="json").status_code == 404
    assert api.post(f"/api/v1/crypto/client/portfolios/{pid}/kill-switch/").status_code == 404

    # 6) Plan with allow_crypto=False blocks creation
    no_crypto_plan = Plan.objects.create(
        code="pro", name="No Crypto Plan", allow_crypto=False, max_live_crypto_portfolios=0, max_paper_crypto_portfolios=0
    )
    client_b.plan = no_crypto_plan
    client_b.save()
    blocked = api.post(
        "/api/v1/crypto/client/portfolios/",
        {"name": "Bloqueado", "environment": "paper_live_data", "bundle_id": bundle.id},
        format="json",
    )
    assert blocked.status_code == 400
    assert "Crypto 24/7" in blocked.data["error"]


@pytest.mark.django_db
@patch("apps.crypto_perps.engine.send_to_telegram", return_value=True)
def test_admin_propagation_dry_run_closing_only_and_close_now_rotations(_mock_tg):
    staff = User.objects.create_user(email="staff_rot@test.com", username="staff_rot", password="pw", is_staff=True)
    client_user = User.objects.create_user(email="client_rot@test.com", username="client_rot", password="pw")
    btc, eth, sol, avax = _create_exchange_symbols()
    bar_t = _seed_trending_candles(sol, n=420, trend="up_fresh")

    bundle = CryptoBundle.objects.create(
        slug="motor-rotacion",
        name="Motor Rotación",
        is_active=True,
        is_published=True,
        sizing_mode="equal_weight",
        nominal_leverage=3,
        max_gross_leverage=Decimal("1.2000"),
    )
    bundle.symbols.set([btc, eth, sol])

    api = APIClient()
    api.force_authenticate(user=client_user)
    created = api.post(
        "/api/v1/crypto/client/portfolios/",
        {"name": "Client Managed", "environment": "paper_live_data", "bundle_id": bundle.id, "initial_capital_usdt": "1500"},
        format="json",
    )
    assert created.status_code == 201
    port = CryptoPortfolio.objects.get(pk=created.data["id"])

    # Client activates portfolio and 8h cycle opens a LONG on SOLUSDT (while BTC & ETH remain flat)
    port.trading_enabled = True
    port.save()
    ps_sol = CryptoPortfolioSymbol.objects.get(portfolio=port, exchange_symbol=sol)
    ps_sol.cold_start_checked = True
    ps_sol.save()

    run = run_8h_preclose_cycle_for_portfolio(port, bar_open_time=bar_t)
    assert run.status == "done"
    ps_sol.refresh_from_db()
    assert ps_sol.position == 1

    # Admin updates bundle: changes leverage 3->5, removes ETH (flat) and SOL (open LONG!), adds AVAX
    api.force_authenticate(user=staff)
    upd = api.patch(
        f"/api/v1/ops/crypto-bundles/{bundle.id}/",
        {
            "nominal_leverage": 5,
            "max_gross_leverage": "1.5000",
            "symbol_ids": [btc.id, avax.id],
        },
        format="json",
    )
    assert upd.status_code == 200
    assert upd.data["version"] == 2
    assert upd.data["outdated_portfolios_count"] == 1

    # 1) dry_run=True previews exact changes without touching DB
    preview = api.post(
        f"/api/v1/ops/crypto-bundles/{bundle.id}/propagate/",
        {"dry_run": True, "removed_positions_action": "closing_only"},
        format="json",
    )
    assert preview.status_code == 200
    assert preview.data["dry_run"] is True
    assert preview.data["portfolios_affected"] == 1
    assert preview.data["open_removed_positions_count"] == 1
    p_rep = preview.data["portfolios"][0]
    assert p_rep["symbols_activated"] == ["AVAXUSDT"]
    assert p_rep["symbols_closing_only"] == ["SOLUSDT"]
    assert p_rep["symbols_disabled_flat"] == ["ETHUSDT"]
    assert "nominal_leverage" in p_rep["param_changes"]

    port.refresh_from_db()
    assert port.nominal_leverage == 3  # Still untouched after dry_run

    # 2) Execute propagation with removed_positions_action='closing_only'
    exec_prop = api.post(
        f"/api/v1/ops/crypto-bundles/{bundle.id}/propagate/",
        {"dry_run": False, "removed_positions_action": "closing_only"},
        format="json",
    )
    assert exec_prop.status_code == 200
    port.refresh_from_db()
    assert port.nominal_leverage == 5
    assert port.max_gross_leverage == Decimal("1.5000")
    assert port.synced_bundle_version == 2

    ps_avax = CryptoPortfolioSymbol.objects.get(portfolio=port, exchange_symbol=avax)
    ps_eth = CryptoPortfolioSymbol.objects.get(portfolio=port, exchange_symbol=eth)
    ps_sol.refresh_from_db()
    assert ps_avax.status == "active"
    assert ps_eth.status == "disabled"
    assert ps_sol.status == "closing_only"
    assert ps_sol.position == 1  # Still open, NOT abruptly liquidated!

    # 3) If Admin later runs propagate with removed_positions_action='close_now', SOL is flattened immediately
    close_now_res = api.post(
        f"/api/v1/ops/crypto-bundles/{bundle.id}/propagate/",
        {"dry_run": False, "removed_positions_action": "close_now"},
        format="json",
    )
    assert close_now_res.status_code == 200
    assert close_now_res.data["symbols_closed_now"] == 1
    ps_sol.refresh_from_db()
    assert ps_sol.position == 0
    assert ps_sol.status == "disabled"
    assert CryptoTrade.objects.filter(portfolio=port, exchange_symbol=sol, exit_reason="manual").count() == 1


@pytest.mark.django_db
@patch("apps.crypto_perps.engine.send_to_telegram", return_value=True)
def test_client_credentials_live_limit_kill_switch_and_nav_daily(_mock_tg):
    client_user = User.objects.create_user(email="live_cli@test.com", username="live_cli", password="pw")
    _, _, sol, _ = _create_exchange_symbols()
    bar_t = _seed_trending_candles(sol, n=420, trend="up_fresh")

    bundle = CryptoBundle.objects.create(
        slug="motor-live",
        name="Motor Live",
        is_active=True,
        is_published=True,
        sizing_mode="equal_weight",
    )
    bundle.symbols.set([sol])

    api = APIClient()
    api.force_authenticate(user=client_user)

    # Test & save encrypted Binance Live credentials
    with patch("apps.crypto_perps.views.BinanceFuturesClient.test_connection", return_value={"ok": True, "can_trade": True}):
        test_res = api.post(
            "/api/v1/crypto/client/credentials/test/",
            {"api_key": "ABCD12345678", "api_secret": "SECRET9999"},
            format="json",
        )
        assert test_res.status_code == 200

        cred_res = api.post(
            "/api/v1/crypto/client/credentials/",
            {"label": "Mi Binance Personal", "api_key": "ABCD12345678", "api_secret": "SECRET9999"},
            format="json",
        )
        assert cred_res.status_code == 201
        cred_id = cred_res.data["credential"]["id"]
        assert cred_res.data["credential"]["key_fingerprint"] == "5678"

    # Verify raw secret is encrypted in DB and never returned by GET
    cred_list = api.get("/api/v1/crypto/client/credentials/")
    assert cred_list.status_code == 200
    assert len(cred_list.data) == 1
    assert "api_secret" not in cred_list.data[0]
    db_cred = CryptoCredential.objects.get(pk=cred_id)
    assert db_cred.get_secrets()["api_key"] == "ABCD12345678"

    # Create 1 Live portfolio (max_live_crypto_portfolios=1 -> 2nd Live is blocked)
    with patch("apps.crypto_perps.bundles.reconcile_portfolio_state", return_value={}):
        live1 = api.post(
            "/api/v1/crypto/client/portfolios/",
            {"name": "Mi Live Binance", "environment": "live", "bundle_id": bundle.id, "credential_id": cred_id},
            format="json",
        )
        assert live1.status_code == 201
        live2 = api.post(
            "/api/v1/crypto/client/portfolios/",
            {"name": "Segundo Live", "environment": "live", "bundle_id": bundle.id, "credential_id": cred_id},
            format="json",
        )
        assert live2.status_code == 400
        assert "máximo 1" in live2.data["error"]

    # Create Paper portfolio, activate, open position, verify open_positions visibility & Kill Switch
    paper = api.post(
        "/api/v1/crypto/client/portfolios/",
        {"name": "Paper KillSwitch", "environment": "paper_live_data", "bundle_id": bundle.id, "initial_capital_usdt": "1000"},
        format="json",
    )
    assert paper.status_code == 201
    port = CryptoPortfolio.objects.get(pk=paper.data["id"])
    port.trading_enabled = True
    port.save()
    ps = CryptoPortfolioSymbol.objects.get(portfolio=port, exchange_symbol=sol)
    ps.cold_start_checked = True
    ps.save()

    run_8h_preclose_cycle_for_portfolio(port, bar_open_time=bar_t)
    detail = api.get(f"/api/v1/crypto/client/portfolios/{port.id}/")
    assert detail.status_code == 200
    assert len(detail.data["open_positions"]) == 1
    assert detail.data["open_positions"][0]["symbol"] == "SOLUSDT"
    assert detail.data["open_positions"][0]["side"] == "LONG"

    # Cannot delete portfolio while position is open
    assert api.delete(f"/api/v1/crypto/client/portfolios/{port.id}/").status_code == 400

    # Record CryptoBundleNavDaily track record
    port.equity_usdt = Decimal("1050.0000")
    port.save(update_fields=["equity_usdt"])
    updated_navs = record_crypto_bundle_nav_daily(as_of_date=timezone.now().date() + timedelta(days=1))
    assert updated_navs >= 1
    nav_row = CryptoBundleNavDaily.objects.filter(bundle=bundle).first()
    assert nav_row is not None
    assert nav_row.nav > Decimal("100")

    # Client executes Emergency Kill Switch -> pauses and flattens immediately
    ks = api.post(f"/api/v1/crypto/client/portfolios/{port.id}/kill-switch/")
    assert ks.status_code == 200
    assert ks.data["portfolio"]["trading_enabled"] is False
    assert ks.data["portfolio"]["open_positions"] == []
    assert len(ks.data["portfolio"]["recent_trades"]) == 1
    assert ks.data["portfolio"]["recent_trades"][0]["exit_reason"] == "kill_switch"
