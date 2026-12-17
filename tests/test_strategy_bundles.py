from datetime import date
from decimal import Decimal
from unittest.mock import patch

import pytest
from django.contrib.auth import get_user_model
from rest_framework.test import APIClient

from apps.accounting.models import LogicalPosition
from apps.instruments.models import Instrument
from apps.marketdata.models import LatestQuote
from apps.portfolios.allocation_changes import apply_pending_allocation_changes
from apps.portfolios.bundles import compile_strategy_weights, compute_bundle_backtest_metrics
from apps.portfolios.models import (
    Allocation,
    AllocationChange,
    ClientPlatformConfig,
    Portfolio,
    PortfolioBundleAllocation,
    RecommendedAllocation,
    RecommendedPortfolio,
)
from apps.strategies.models import Strategy

User = get_user_model()


@pytest.fixture
def staff_user(db):
    return User.objects.create_user(
        username="admin_bundles",
        email="admin_bundles@example.com",
        password="secret",
        is_staff=True,
        is_superuser=True,
    )


@pytest.fixture
def client_user(db):
    return User.objects.create_user(
        username="client_bundles",
        email="client_bundles@example.com",
        password="secret",
        is_staff=False,
    )


@pytest.fixture
def sample_strategies(db):
    s1 = Strategy.objects.create(slug="bot-qqq", name="Bot QQQ Trend", kind="one_strategy")
    s2 = Strategy.objects.create(slug="bot-spy", name="Bot SPY Momentum", kind="one_strategy")
    s3 = Strategy.objects.create(slug="bot-gld", name="Bot GLD Defense", kind="one_strategy")
    return s1, s2, s3


@pytest.fixture
def sample_bundles(db, sample_strategies):
    s1, s2, s3 = sample_strategies
    b1 = RecommendedPortfolio.objects.create(
        slug="motor-crecimiento",
        name="Motor Crecimiento Puro",
        short_description="Enfoque en crecimiento tecnológico",
        category="growth",
        risk_level="growth",
        risk_score=4,
        is_active=True,
        is_published=True,
        cagr_1y=Decimal("28.50"),
        cagr_5y=Decimal("21.10"),
        max_drawdown=Decimal("-18.40"),
    )
    RecommendedAllocation.objects.create(recommended=b1, strategy=s1, target_weight=Decimal("0.5000"))
    RecommendedAllocation.objects.create(recommended=b1, strategy=s2, target_weight=Decimal("0.5000"))

    b2 = RecommendedPortfolio.objects.create(
        slug="motor-defensivo",
        name="Motor Thanos Defensivo",
        short_description="Protección y baja volatilidad",
        category="defensive",
        risk_level="conservative",
        risk_score=2,
        is_active=True,
        is_published=True,
        cagr_1y=Decimal("12.20"),
        cagr_5y=Decimal("10.80"),
        max_drawdown=Decimal("-8.10"),
    )
    RecommendedAllocation.objects.create(recommended=b2, strategy=s1, target_weight=Decimal("0.3000"))
    RecommendedAllocation.objects.create(recommended=b2, strategy=s3, target_weight=Decimal("0.7000"))

    b_draft = RecommendedPortfolio.objects.create(
        slug="motor-borrador",
        name="Motor En Laboratorio",
        is_active=True,
        is_published=False,
    )
    RecommendedAllocation.objects.create(recommended=b_draft, strategy=s3, target_weight=Decimal("1.0000"))
    return b1, b2, b_draft


@pytest.mark.django_db
def test_compile_strategy_weights_shared_bot_math(sample_bundles, sample_strategies):
    b1, b2, _ = sample_bundles
    s1, s2, s3 = sample_strategies
    # 60% b1 (50% s1, 50% s2) + 40% b2 (30% s1, 70% s3)
    # s1 = 0.30 + 0.12 = 0.42; s2 = 0.30; s3 = 0.28
    compiled = compile_strategy_weights({b1.id: Decimal("0.6000"), b2.id: Decimal("0.4000")})
    assert compiled[s1.id] == Decimal("0.4200")
    assert compiled[s2.id] == Decimal("0.3000")
    assert compiled[s3.id] == Decimal("0.2800")


@pytest.mark.django_db
def test_client_black_box_permissions_and_defaults(client_user, sample_bundles, sample_strategies):
    b1, b2, b_draft = sample_bundles
    s1, _, _ = sample_strategies

    # Configurar defaults de plataforma
    cfg = ClientPlatformConfig.get_solo()
    cfg.default_rebalance_frequency = "monthly"
    cfg.default_rebalance_tolerance = Decimal("0.1200")
    cfg.default_cash_sweep_enabled = True
    cfg.save()

    api = APIClient()
    api.force_authenticate(user=client_user)

    # 1. Cliente NO puede acceder a /api/v1/strategies/ (caja negra)
    assert api.get("/api/v1/strategies/").status_code == 403

    # 2. Cliente ve solo Motores publicados en /api/v1/bundles/ sin bots internos
    res = api.get("/api/v1/bundles/")
    assert res.status_code == 200
    slugs = [b["slug"] for b in res.data]
    assert "motor-crecimiento" in slugs
    assert "motor-defensivo" in slugs
    assert "motor-borrador" not in slugs
    assert "allocations" not in res.data[0]

    # 3. Cliente NO puede crear portafolio sandbox
    res_sb = api.post("/api/v1/portfolios/", {"name": "Test Sandbox", "kind": "sandbox"}, format="json")
    assert res_sb.status_code == 403

    # 4. Cliente crea portafolio paper -> entra en managed_bundles con defaults del sistema
    res_p = api.post("/api/v1/portfolios/", {"name": "Mi Portafolio", "kind": "paper"}, format="json")
    assert res_p.status_code == 201
    pid = res_p.data["id"]
    assert res_p.data["management_mode"] == "managed_bundles"
    assert res_p.data["rebalance_frequency"] == "monthly"
    assert float(res_p.data["rebalance_tolerance"]) == pytest.approx(0.12)
    assert res_p.data["cash_sweep_enabled"] is True

    # 5. Cliente NO puede editar rebalance_frequency pero SÍ cash_sweep_enabled
    res_forbid = api.patch(f"/api/v1/portfolios/{pid}/", {"rebalance_frequency": "daily"}, format="json")
    assert res_forbid.status_code == 403
    res_ok = api.patch(f"/api/v1/portfolios/{pid}/", {"cash_sweep_enabled": False}, format="json")
    assert res_ok.status_code == 200
    assert res_ok.data["cash_sweep_enabled"] is False

    # 6. Cliente NO puede tocar /allocations/ ni /drift/ de bots
    assert api.get(f"/api/v1/portfolios/{pid}/allocations/").status_code == 403
    assert api.get(f"/api/v1/portfolios/{pid}/drift/").status_code == 403

    # 7. Cliente NO puede vincular broker manual
    res_manual = api.post(
        f"/api/v1/portfolios/{pid}/broker-accounts/",
        {"display_name": "eToro", "provider": "manual", "execution_mode": "manual", "environment": "paper"},
        format="json",
    )
    assert res_manual.status_code == 400

    # 8. Cliente NO puede asignar un Motor no publicado
    res_unpub = api.put(
        f"/api/v1/portfolios/{pid}/bundles/",
        {"bundles": [{"bundle": b_draft.id, "target_weight": 0.5}], "apply_at": "next_session"},
        format="json",
    )
    assert res_unpub.status_code == 400

    # 9. Cliente asigna 60% b1 + 30% b2 (deja 10% efectivo libre) -> compila Allocation correctamente
    res_assign = api.put(
        f"/api/v1/portfolios/{pid}/bundles/",
        {
            "bundles": [
                {"bundle": b1.id, "target_weight": 0.60},
                {"bundle": b2.id, "target_weight": 0.30},
            ],
            "apply_at": "next_session",
        },
        format="json",
    )
    assert res_assign.status_code == 200
    assert res_assign.data["changed"] is True

    # Verificar compilación real en BD: s1 = 0.30 + 0.09 = 0.39, s2 = 0.30, s3 = 0.21
    allocs = {a.strategy_id: a.target_weight for a in Allocation.objects.filter(portfolio_id=pid, enabled=True)}
    assert allocs[s1.id] == Decimal("0.3900")
    assert sum(allocs.values()) == Decimal("0.9000")

    # 10. Al consultar el portafolio, el cliente NO ve bots internos en `allocations`
    res_detail = api.get(f"/api/v1/portfolios/{pid}/")
    assert res_detail.status_code == 200
    assert res_detail.data["allocations"] == []
    assert len(res_detail.data["bundle_allocations"]) == 2


@pytest.mark.django_db
def test_client_positions_sanitized_and_aggregated(client_user, sample_bundles, sample_strategies):
    b1, _, _ = sample_bundles
    s1, s2, _ = sample_strategies
    inst = Instrument.objects.create(symbol="QQQ", name="Invesco QQQ", asset_class="etf")
    from django.utils import timezone
    LatestQuote.objects.create(instrument=inst, price=Decimal("500.00"), timestamp=timezone.now())

    p = Portfolio.objects.create(user=client_user, kind="paper", management_mode="managed_bundles", name="P1")
    LogicalPosition.objects.create(portfolio=p, strategy=s1, instrument=inst, qty=Decimal("10"), avg_cost=Decimal("450"))
    LogicalPosition.objects.create(portfolio=p, strategy=s2, instrument=inst, qty=Decimal("5"), avg_cost=Decimal("480"))

    api = APIClient()
    api.force_authenticate(user=client_user)
    res = api.get(f"/api/v1/portfolios/{p.id}/positions/")
    assert res.status_code == 200
    assert len(res.data["positions"]) == 1
    pos = res.data["positions"][0]
    assert pos["symbol"] == "QQQ"
    assert pos["qty"] == pytest.approx(15.0)
    assert "strategy" not in pos
    assert "strategy_name" not in pos


@pytest.mark.django_db
def test_bundle_next_rebalance_and_admin_propagation(staff_user, client_user, sample_bundles, sample_strategies):
    b1, b2, _ = sample_bundles
    s1, s2, s3 = sample_strategies

    client_api = APIClient()
    client_api.force_authenticate(user=client_user)
    res_p = client_api.post("/api/v1/portfolios/", {"name": "Cliente 1", "kind": "paper"}, format="json")
    pid = res_p.data["id"]

    # Cliente asigna 100% a b1 en next_session
    res1 = client_api.put(
        f"/api/v1/portfolios/{pid}/bundles/",
        {"bundles": [{"bundle": b1.id, "target_weight": 1.0}], "apply_at": "next_session"},
        format="json",
    )
    assert res1.status_code == 200

    # Cliente pide cambiar a 50% b1 + 50% b2 en next_rebalance
    res2 = client_api.put(
        f"/api/v1/portfolios/{pid}/bundles/",
        {
            "bundles": [
                {"bundle": b1.id, "target_weight": 0.5},
                {"bundle": b2.id, "target_weight": 0.5},
            ],
            "apply_at": "next_rebalance",
        },
        format="json",
    )
    assert res2.status_code == 200
    assert len(res2.data["pending_bundle_changes"]) == 2
    assert AllocationChange.objects.filter(portfolio_id=pid, status="pending").exists()

    # Al aplicar cambios pendientes en fecha de rebalanceo, PortfolioBundleAllocation se finaliza
    portfolio = Portfolio.objects.get(pk=pid)
    applied = apply_pending_allocation_changes(portfolio, date(2026, 12, 31), force=True)
    assert len(applied) > 0
    pba1 = PortfolioBundleAllocation.objects.get(portfolio=portfolio, bundle=b1)
    pba2 = PortfolioBundleAllocation.objects.get(portfolio=portfolio, bundle=b2)
    assert pba1.target_weight == Decimal("0.5000")
    assert pba1.pending_target_weight is None
    assert pba2.target_weight == Decimal("0.5000")
    assert pba2.enabled is True

    # Ahora Admin edita b1 (cambia pesos internos -> sube version a v2) y propaga en dry_run + real
    admin_api = APIClient()
    admin_api.force_authenticate(user=staff_user)
    res_edit = admin_api.patch(
        f"/api/v1/ops/bundles/{b1.id}/",
        {
            "allocations": [
                {"strategy": s1.id, "target_weight": 0.8},
                {"strategy": s2.id, "target_weight": 0.2},
            ]
        },
        format="json",
    )
    assert res_edit.status_code == 200
    assert res_edit.data["version"] == 2
    assert res_edit.data["outdated_portfolios_count"] == 1

    # Dry run preview
    res_dry = admin_api.post(
        f"/api/v1/ops/bundles/{b1.id}/propagate/",
        {"apply_at": "next_session", "dry_run": True},
        format="json",
    )
    assert res_dry.status_code == 200
    assert res_dry.data["outdated_count"] == 1

    # Propagación real
    res_prop = admin_api.post(
        f"/api/v1/ops/bundles/{b1.id}/propagate/",
        {"apply_at": "next_session", "dry_run": False},
        format="json",
    )
    assert res_prop.status_code == 200
    assert res_prop.data["updated_count"] == 1

    # Nuevo peso compilado de s1: 0.50 * 0.80 + 0.50 * 0.30 = 0.55
    s1_alloc = Allocation.objects.get(portfolio_id=pid, strategy=s1)
    assert s1_alloc.target_weight == Decimal("0.5500")
    pba1.refresh_from_db()
    assert pba1.synced_bundle_version == 2


@pytest.mark.django_db
def test_compute_bundle_backtest_metrics_combines_curves(sample_strategies):
    s1, s2, _ = sample_strategies
    fake_curve_1 = [
        {"date": "2021-01-04", "strategy_value": 100000.0},
        {"date": "2022-01-03", "strategy_value": 120000.0},
        {"date": "2023-01-03", "strategy_value": 110000.0},
        {"date": "2024-01-02", "strategy_value": 140000.0},
        {"date": "2025-01-02", "strategy_value": 170000.0},
        {"date": "2026-01-02", "strategy_value": 204000.0},
    ]
    fake_curve_2 = [
        {"date": "2021-01-04", "strategy_value": 100000.0},
        {"date": "2022-01-03", "strategy_value": 110000.0},
        {"date": "2023-01-03", "strategy_value": 115000.0},
        {"date": "2024-01-02", "strategy_value": 125000.0},
        {"date": "2025-01-02", "strategy_value": 135000.0},
        {"date": "2026-01-02", "strategy_value": 148500.0},
    ]

    def fake_run(self, strategy, start_date, end_date):
        if strategy.id == s1.id:
            return {"equity_curve": fake_curve_1, "cagr_pct": 15.3, "max_drawdown_pct": -8.33}
        return {"equity_curve": fake_curve_2, "cagr_pct": 8.2, "max_drawdown_pct": 0.0}

    with patch("apps.strategies.backtest.BacktestEngine.run_for_strategy", new=fake_run):
        res = compute_bundle_backtest_metrics(
            [(s1, Decimal("0.5")), (s2, Decimal("0.5"))],
            years=5,
            end_date="2026-01-02",
        )
    assert res["cagr_1y"] == pytest.approx(15.0, abs=0.5)
    assert res["cagr_5y"] > 10.0
    assert res["max_drawdown"] <= 0.0
    assert res["metrics_as_of"] == "2026-01-02"
    assert len(res["equity_curve"]) == 6


@pytest.mark.django_db
def test_bundle_backtest_mixed_with_fundamental_spy_mode_b_proxy():
    import numpy as np
    import pandas as pd
    from apps.portfolios.bundles import _simulate_spy_mode_b_proxy
    from apps.strategies.models import StrategyVersion

    # 1. Verificar propiedad matemática exacta del Proxy SPY Modo B:
    #    CAGR 1.0x SPY y volatilidad diaria exactamente 1.5x SPY.
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2021-01-04", "2026-01-02")
    raw_lr = rng.normal(0.0004, 0.01, len(idx))
    spy_close = 100.0 * np.exp(np.cumsum(raw_lr))
    spy_df = pd.DataFrame(
        {"Open": spy_close, "High": spy_close, "Low": spy_close, "Close": spy_close, "Volume": 1000.0},
        index=idx,
    )

    with patch("apps.strategies.backtest.fetch_historical_ohlcv", return_value=spy_df):
        proxy_eq = _simulate_spy_mode_b_proxy("2021-01-04", "2026-01-02", vol_mult=1.5)

    spy_ratio = float(spy_close[-1] / spy_close[0])
    proxy_ratio = float(proxy_eq.iloc[-1] / proxy_eq.iloc[0])
    assert proxy_ratio == pytest.approx(spy_ratio, rel=1e-4)

    spy_vol = float(np.log(pd.Series(spy_close) / pd.Series(spy_close).shift(1)).dropna().std())
    proxy_vol = float(np.log(proxy_eq / proxy_eq.shift(1)).dropna().std())
    assert proxy_vol == pytest.approx(spy_vol * 1.5, rel=1e-3)

    # 2. Verificar backtest combinado: 1 bot técnico real + 1 bot ranked_allocation con fundamentales -> Proxy SPY Modo B
    s_tech = Strategy.objects.create(slug="spy-calm-test", name="SPY Calm", kind="one_strategy")
    s_fund = Strategy.objects.create(slug="garp-fund-test", name="GARP Fundamental", kind="ranked_allocation")
    StrategyVersion.objects.create(
        strategy=s_fund,
        version=1,
        status="live",
        params={"metrics": [{"key": "fcf_yield", "weight": 1.0}, {"key": "peg", "weight": 1.0}]},
    )

    fake_tech_curve = [{"date": str(d.date()), "strategy_value": 100000.0 * (1.0 + 0.0005 * i)} for i, d in enumerate(idx[::8])]

    with patch("apps.strategies.backtest.BacktestEngine.run_for_strategy", return_value={"equity_curve": fake_tech_curve}), \
         patch("apps.strategies.backtest.fetch_historical_ohlcv", return_value=spy_df):
        res = compute_bundle_backtest_metrics(
            [(s_tech, Decimal("0.6")), (s_fund, Decimal("0.4"))],
            years=5,
            end_date="2026-01-02",
            proxy_vol_mult=1.5,
        )

    assert res["real_weight_pct"] == pytest.approx(60.0)
    assert res["proxy_weight_pct"] == pytest.approx(40.0)
    by_id = {r["strategy_id"]: r for r in res["strategies"]}
    assert by_id[s_tech.id]["simulation_mode"] == "real_backtest"
    assert by_id[s_fund.id]["simulation_mode"] == "proxy_spy_mode_b"
    assert res["max_drawdown"] <= 0.0


@pytest.mark.django_db
def test_ranked_fundamental_strategy_mode_simulates_per_ticker():
    import pandas as pd
    from apps.strategies.models import StrategyInstrument, StrategyVersion

    inst_a = Instrument.objects.create(symbol="AAPL", name="Apple", asset_class="equity")
    inst_b = Instrument.objects.create(symbol="MSFT", name="Microsoft", asset_class="equity")

    s_mag = Strategy.objects.create(slug="mag10-test", name="MAG10 Test", kind="ranked_allocation")
    v = StrategyVersion.objects.create(
        strategy=s_mag,
        version=1,
        status="live",
        params={
            "metrics": [{"key": "fcf_yield", "weight": 1.0}, {"key": "peg", "weight": 1.0}],
            "execution": {"mode": "strategy", "strategy_name": "Combo_ZCrossDema", "params": {}},
        },
    )
    StrategyInstrument.objects.create(version=v, instrument=inst_a, role="traded", weight=Decimal("0.5"))
    StrategyInstrument.objects.create(version=v, instrument=inst_b, role="traded", weight=Decimal("0.5"))

    idx = pd.bdate_range("2021-01-04", "2026-01-02")
    curve_a = [{"date": str(d.date()), "strategy_value": 100000.0 * (1.0 + 0.001 * i)} for i, d in enumerate(idx[::20])]
    # Simular ticker B que empezó más tarde (IPO reciente)
    curve_b = [{"date": str(d.date()), "strategy_value": 100000.0 * (1.0 + 0.002 * i)} for i, d in enumerate(idx[400::20])]

    def fake_run_for_config(self, traded_symbol, **kwargs):
        return {"equity_curve": curve_a if traded_symbol == "AAPL" else curve_b}

    with patch("apps.strategies.backtest.BacktestEngine.run_for_config", new=fake_run_for_config):
        res = compute_bundle_backtest_metrics(
            [(s_mag, Decimal("1.0"))],
            years=5,
            end_date="2026-01-02",
        )

    assert res["real_weight_pct"] == pytest.approx(100.0)
    assert res["proxy_weight_pct"] == pytest.approx(0.0)
    st = res["strategies"][0]
    assert st["simulation_mode"] == "real_ticker_strategy"
    assert "Combo_ZCrossDema" in st["simulation_label"]
    assert "2/2" in st["simulation_label"]


@pytest.mark.django_db
def test_live_nav_tracker_records_strategy_and_bundle_history(client_user, sample_bundles, sample_strategies):
    from apps.accounting.models import BundleNavDaily, SleevePnlDaily, StrategyNavDaily
    from apps.accounting.nav_tracker import record_live_nav_snapshots, summarize_nav_history

    b1, _, _ = sample_bundles  # 50% s1, 50% s2
    s1, s2, _ = sample_strategies
    p = Portfolio.objects.create(user=client_user, kind="paper", management_mode="custom_bots", name="TrackP")

    # Día 1: base
    SleevePnlDaily.objects.create(portfolio=p, strategy=s1, date=date(2026, 12, 10), sleeve_value=Decimal("10000"), pnl=Decimal("0"))
    SleevePnlDaily.objects.create(portfolio=p, strategy=s2, date=date(2026, 12, 10), sleeve_value=Decimal("10000"), pnl=Decimal("0"))
    record_live_nav_snapshots(date(2026, 12, 10))

    # Día 2: s1 +2% (+200), s2 -1% (-100) -> bundle b1 (50/50) = +0.5%
    SleevePnlDaily.objects.create(portfolio=p, strategy=s1, date=date(2026, 12, 11), sleeve_value=Decimal("10200"), pnl=Decimal("200"))
    SleevePnlDaily.objects.create(portfolio=p, strategy=s2, date=date(2026, 12, 11), sleeve_value=Decimal("9900"), pnl=Decimal("-100"))
    record_live_nav_snapshots(date(2026, 12, 11))

    s1_nav = StrategyNavDaily.objects.get(strategy=s1, date=date(2026, 12, 11))
    s2_nav = StrategyNavDaily.objects.get(strategy=s2, date=date(2026, 12, 11))
    b1_nav = BundleNavDaily.objects.get(bundle=b1, date=date(2026, 12, 11))

    assert s1_nav.source == "live_sleeves"
    assert float(s1_nav.nav) == pytest.approx(102.0, rel=1e-4)
    assert float(s2_nav.nav) == pytest.approx(99.0, rel=1e-4)
    assert float(b1_nav.nav) == pytest.approx(100.5, rel=1e-4)

    summary = summarize_nav_history(BundleNavDaily.objects.filter(bundle=b1).order_by("date"))
    assert summary["observations"] == 2
    assert summary["total_return_pct"] == pytest.approx(0.5, abs=0.05)


