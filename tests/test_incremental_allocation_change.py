"""Cambio de pesos incremental: solo se mueven las mangas que cambian, con la caja disponible."""
from decimal import Decimal
from unittest.mock import patch

import pytest

from apps.accounting.sleeves import sleeve_values
from apps.portfolios.models import Allocation
from apps.trading.rebalance_policy import plan_incremental_funding, portfolio_rebalance_mode
from tests.test_allocation_changes import _client, _put
from tests.test_sleeve_accounting import _bot, _portfolio, _run, _set_price
from tests.test_two_level_rebalance import _mark_done, _transfers, dates

D = Decimal


def _setup(**portfolio_kw):
    """A 30% (QQQ), B 30% (SPY), C 40% (IWM); D (DIA) existe pero sin asignar. A duplica su precio."""
    p = _portfolio(**portfolio_kw)
    a = _bot(p, "QQQ", "100", "0.3")
    b = _bot(p, "SPY", "100", "0.3")
    c = _bot(p, "IWM", "100", "0.4")
    d = _bot(p, "DIA", "100", "0")
    Allocation.objects.filter(pk=d[3].pk).update(enabled=False)
    with dates(False, False):
        _mark_done(_run(p))
    _set_price(a[2], "200")  # A: 3000 -> 6000; equity 13000
    return p, a[0], b[0], c[0], d[0]


def _change(p, a, b, c, d, apply_at=None):
    # Se elimina C, D entra con 50%, B baja de 30% a 20% y A se queda en 30%.
    return _put(p, {a.id: "0.3", b.id: "0.2", c.id: "0", d.id: "0.5"}, apply_at=apply_at)


@pytest.mark.django_db
def test_only_changed_sleeves_move_and_unchanged_keeps_its_gain():
    p, a, b, c, d = _setup(rebalance_frequency="quarterly")
    res = _change(p, a, b, c, d)
    assert res.status_code == 200, res.data
    plan = res.data["plan"]
    assert plan["mode"] == "incremental"
    assert plan["shortfall_total"] == 2100.0  # D necesita 6500; disponible 400 (B) + 4000 (C)

    with dates(False, False):
        run = _run(p)

    assert run.decisions["rebalance_mode"] == "incremental"
    values = sleeve_values(p)
    assert values[a.id]["value"] == D("6000")          # A no se toca: conserva su ganancia
    assert values[b.id]["value"] == D("2600")          # 20% de 13000
    assert values[d.id]["value"] == D("4400")          # solo la caja disponible
    assert values[c.id]["value"] == D("0")             # C liquidada
    assert not _transfers(p).filter(strategy=a).exists()
    assert run.targets.get(strategy=a).delta_qty == 0
    assert run.targets.get(strategy=c).reason == "liquidate_disabled_allocation"
    p.refresh_from_db()
    assert p.pending_sleeve_funding == {str(d.id): "2100.00"}


@pytest.mark.django_db
def test_shortfall_waits_for_portfolio_rebalance_date_then_full_reset():
    p, a, b, c, d = _setup(rebalance_frequency="quarterly")
    _change(p, a, b, c, d)
    with dates(False, False):
        _mark_done(_run(p))

    # Sesión siguiente fuera de fecha: el faltante sigue pendiente, nada se mueve.
    with dates(False, False):
        run = _run(p)
    _mark_done(run)
    assert run.decisions["portfolio_reset"] is None
    assert sleeve_values(p)[d.id]["value"] == D("4400")

    # Fecha de rebalanceo del portafolio: reajuste completo y se limpia el faltante.
    with dates(True, False):
        run = _run(p)
    assert run.decisions["portfolio_reset"] == "funding_catch_up"
    values = sleeve_values(p)
    assert values[a.id]["value"] == D("3900") and values[d.id]["value"] == D("6500")
    p.refresh_from_db()
    assert p.pending_sleeve_funding == {}


@pytest.mark.django_db
def test_increase_is_funded_with_unassigned_cash_without_touching_others():
    p = _portfolio()
    a = _bot(p, "QQQ", "100", "0.3")
    b = _bot(p, "SPY", "100", "0.5")  # 20% sin asignar
    with dates(False, False):
        _mark_done(_run(p))
    res = _put(p, {a[0].id: "0.4"})
    assert res.data["plan"]["mode"] == "incremental"
    assert res.data["plan"]["shortfall_total"] == 0.0

    with dates(False, False):
        run = _run(p)
    values = sleeve_values(p)
    assert values[a[0].id]["value"] == D("4000") and values[b[0].id]["value"] == D("5000")
    assert run.decisions["incremental_funding"]["funded"] == 1000.0
    p.refresh_from_db()
    assert p.pending_sleeve_funding == {}


@pytest.mark.django_db
def test_change_on_rebalance_date_without_shortfall_stays_incremental():
    p, a, b, c, d = _setup(rebalance_frequency="quarterly")
    _put(p, {c.id: "0", d.id: "0.3"})  # D necesita 3900 <= 4000 que libera C: sin faltante
    with dates(True, False):
        run = _run(p)
    # A (60% real vs 30%) está fuera de banda: en fecha manda el reajuste completo.
    assert run.decisions["portfolio_reset"] == "portfolio_band_exceeded"

    p2 = _portfolio()
    x = _bot(p2, "XLK", "100", "0.5")
    y = _bot(p2, "XLF", "100", "0.5")
    with dates(False, False):
        _mark_done(_run(p2))
    _put(p2, {x[0].id: "0.6", y[0].id: "0.4"})
    with dates(True, False):
        run = _run(p2)
    assert run.decisions["rebalance_mode"] == "incremental"


@pytest.mark.django_db
def test_preview_describes_moves_and_date_without_saving():
    p, a, b, c, d = _setup(rebalance_frequency="monthly")
    body = {
        "allocations": [
            {"strategy": a.id, "target_weight": "0.3"}, {"strategy": b.id, "target_weight": "0.2"},
            {"strategy": c.id, "target_weight": "0"}, {"strategy": d.id, "target_weight": "0.5"},
        ],
        "apply_at": "next_rebalance",
    }
    url = f"/api/v1/portfolios/{p.id}/allocations/preview/"
    with patch("apps.trading.rebalance_policy.is_portfolio_rebalance_date", return_value=False):
        res = _client(p).post(url, {**body, "apply_at": "next_session"}, format="json")
    assert res.status_code == 200, res.data
    plan = res.data
    assert plan["apply_trigger"] == "next_session" and plan["apply_date"]
    rows = {r["strategy_id"]: r for r in plan["sleeves"]}
    assert rows[a.id]["action"] == "unchanged" and rows[a.id]["transfer"] == 0
    assert rows[b.id]["action"] == "decrease" and rows[b.id]["transfer"] == -400.0
    assert rows[c.id]["action"] == "removed" and rows[c.id]["transfer"] == -4000.0
    assert rows[d.id]["action"] == "new" and rows[d.id]["shortfall"] == 2100.0
    text = " ".join(plan["messages"])
    assert "se recortan $400" in text and "se liberan $4,000" in text and "Faltan $2,100" in text
    assert plan["shortfall_resolves_on"]  # próxima fecha mensual

    # En la fecha de rebalanceo hay faltante (y A, 60% real vs 30%, está fuera de banda): se avisa
    # que se reajusta todo.
    res = _client(p).post(url, body, format="json")
    plan = res.data
    assert plan["apply_trigger"] == "portfolio_rebalance" and plan["apply_date"]
    assert plan["mode"] == "full" and plan["reason"] == "funding_catch_up"
    assert plan["shortfall_total"] == 0.0
    assert {r["strategy_id"]: r["action"] for r in plan["sleeves"]}[a.id] == "rebalanced"
    # No se guardó nada
    assert Allocation.objects.get(portfolio=p, strategy=b).target_weight == D("0.3")
    assert not p.allocation_changes.exists()


def test_plan_splits_available_cash_pro_rata_between_increases():
    plan = plan_incremental_funding(
        equity=D("10000"),
        sleeve_values={1: D("5000"), 2: D("2000"), 3: D("3000")},
        target_weights={1: D("0.4"), 2: D("0.3"), 3: D("0.3")},
        changed_ids={1, 2, 3},
    )
    # 1 libera 1000; 2 necesita 1000; 3 no cambia de valor.
    assert plan.transfers == {1: D("-1000.00"), 2: D("1000.00")}
    assert plan.shortfall == {}

    plan = plan_incremental_funding(
        equity=D("10000"),
        sleeve_values={1: D("4000"), 2: D("3000"), 3: D("3000")},
        target_weights={1: D("0.3"), 2: D("0.35"), 3: D("0.35")},
        changed_ids={1, 2, 3},
    )
    # 1000 disponibles para 1000 de necesidad (500 + 500).
    assert plan.transfers == {1: D("-1000.00"), 2: D("500.00"), 3: D("500.00")}

    plan = plan_incremental_funding(
        equity=D("10000"),
        sleeve_values={1: D("10000")},
        target_weights={1: D("0.5"), 2: D("0.3"), 3: D("0.2")},
        changed_ids={2, 3},
    )
    # Sin caja disponible (1 no cambia): todo queda como faltante.
    assert plan.transfers == {} and plan.shortfall == {2: D("3000.00"), 3: D("2000.00")}


def test_mode_manual_rebalance_is_always_full():
    from types import SimpleNamespace
    portfolio = SimpleNamespace(rebalance_tolerance=D("0.05"), rebalance_tolerance_mode="absolute")
    assert portfolio_rebalance_mode(portfolio, {}, {}, D("100"), False, {1}, force_rebalance=True) == \
        ("full", "manual_rebalance")
    assert portfolio_rebalance_mode(portfolio, {}, {}, D("100"), False, {1}) == ("incremental", "allocation_change")
