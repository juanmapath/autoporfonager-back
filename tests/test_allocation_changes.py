"""Cambios de pesos de estrategias: apply_at next_session / next_rebalance y cambios pendientes."""
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import patch

import pytest
from django.core.exceptions import ValidationError
from django.utils import timezone
from rest_framework.test import APIClient

from apps.portfolios.allocation_changes import apply_pending_allocation_changes, estimated_apply_date
from apps.portfolios.models import Allocation, AllocationChange
from apps.trading import tasks
from apps.trading.models import RebalanceRun
from apps.trading.rebalance_policy import next_portfolio_rebalance_date
from core.market_time import is_last_business_day
from tests.test_sleeve_accounting import _run
from tests.test_two_level_rebalance import _transfers, _two_bots, dates

D = Decimal


def _client(portfolio):
    client = APIClient()
    client.force_authenticate(portfolio.user)
    return client


def _put(portfolio, weights, apply_at=None):
    body = {"allocations": [{"strategy": sid, "target_weight": str(w)} for sid, w in weights.items()]}
    if apply_at:
        body["apply_at"] = apply_at
    return _client(portfolio).put(f"/api/v1/portfolios/{portfolio.id}/allocations/", body, format="json")


def _weights(portfolio):
    return {a.strategy_id: a.target_weight for a in Allocation.objects.filter(portfolio=portfolio)}


def _free_today(portfolio):
    """Los runs ya hechos dejan de contar como el programado de hoy (sin tocar su as_of)."""
    RebalanceRun.objects.filter(portfolio=portfolio).update(trigger="manual")


def _orchestrate(portfolio, rebalance_date: bool):
    _free_today(portfolio)
    with patch("apps.trading.rebalance_policy.is_portfolio_rebalance_date", return_value=rebalance_date), \
            dates(rebalance_date, False):
        tasks._orchestrate_portfolio_runs()
    return RebalanceRun.objects.filter(portfolio=portfolio).order_by("-id").first()


# ---------- guardado sin cambios ----------

@pytest.mark.django_db
def test_save_without_changes_touches_nothing_and_does_not_rebalance():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="quarterly")
    before = {a.id: a.updated_at for a in Allocation.objects.filter(portfolio=p)}

    res = _put(p, {s1.id: "0.5", s2.id: "0.5"})
    assert res.status_code == 200, res.data
    assert res.data["changed"] == 0
    assert {a.id: a.updated_at for a in Allocation.objects.filter(portfolio=p)} == before
    assert not AllocationChange.objects.filter(portfolio=p).exists()

    with dates(False, False):
        run = _run(p)
    assert run.decisions["portfolio_reset"] is None
    assert not _transfers(p).exists()


@pytest.mark.django_db
def test_zero_weight_for_unallocated_strategy_creates_no_row():
    p, (s1, *_), (s2, *_) = _two_bots()
    from apps.strategies.models import Strategy
    other = Strategy.objects.create(name="other", slug="other", kind="multi_strategy", engine="multi_signal")
    res = _put(p, {s1.id: "0.5", s2.id: "0.5", other.id: "0"})
    assert res.data["changed"] == 0
    assert not Allocation.objects.filter(portfolio=p, strategy=other).exists()


# ---------- next_session ----------

@pytest.mark.django_db
def test_next_session_applies_now_and_resets_sleeves_next_session():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="quarterly")

    res = _put(p, {s1.id: "0.7", s2.id: "0.3"})  # apply_at por defecto: next_session
    assert res.status_code == 200, res.data
    assert res.data["changed"] == 2
    assert _weights(p) == {s1.id: D("0.7"), s2.id: D("0.3")}
    audit = AllocationChange.objects.filter(portfolio=p)
    assert audit.count() == 2 and all(c.status == "applied" and c.applied for c in audit)

    with dates(False, False):
        run = _run(p)
    assert run.decisions["portfolio_reset"] == "allocation_change"
    assert _transfers(p).exists()


@pytest.mark.django_db
def test_only_changed_rows_are_updated():
    p, (s1, *_), (s2, *_) = _two_bots()
    a2_before = Allocation.objects.get(portfolio=p, strategy=s2).updated_at
    res = _put(p, {s1.id: "0.4", s2.id: "0.5"})
    assert res.data["changed"] == 1
    assert Allocation.objects.get(portfolio=p, strategy=s2).updated_at == a2_before


@pytest.mark.django_db
def test_total_weight_above_100_is_rejected():
    p, (s1, *_), (s2, *_) = _two_bots()
    res = _put(p, {s1.id: "0.7", s2.id: "0.5"})
    assert res.status_code == 400
    assert _weights(p) == {s1.id: D("0.5"), s2.id: D("0.5")}
    # Parcial: solo s1 a 0.6 con s2 vigente en 0.5 -> 110%
    assert _put(p, {s1.id: "0.6"}).status_code == 400


# ---------- next_rebalance ----------

@pytest.mark.django_db
def test_next_rebalance_waits_for_the_portfolio_rebalance_date():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="quarterly")

    res = _put(p, {s1.id: "0.7", s2.id: "0.3"}, apply_at="next_rebalance")
    assert res.status_code == 200, res.data
    assert _weights(p) == {s1.id: D("0.5"), s2.id: D("0.5")}  # Allocation no cambia
    assert len(res.data["pending_changes"]) == 2
    assert res.data["apply_trigger"] == "portfolio_rebalance"
    assert res.data["estimated_apply_date"] is not None

    # Antes de la fecha: no se aplica nada y no hay reajuste.
    run = _orchestrate(p, rebalance_date=False)
    assert run.decisions["portfolio_reset"] is None
    assert _weights(p) == {s1.id: D("0.5"), s2.id: D("0.5")}
    assert AllocationChange.objects.filter(portfolio=p, status="pending").count() == 2
    assert not _transfers(p).exists()

    # En la fecha: se aplican y el allocator reajusta ese mismo día.
    run = _orchestrate(p, rebalance_date=True)
    assert _weights(p) == {s1.id: D("0.7"), s2.id: D("0.3")}
    changes = AllocationChange.objects.filter(portfolio=p)
    assert all(c.status == "applied" and c.applied and c.resolved_at for c in changes)
    assert run.decisions["portfolio_reset"] == "allocation_change"
    assert run.targets.get(strategy=s1).sleeve_capital == D("7000")


@pytest.mark.django_db
def test_new_pending_change_replaces_previous_one():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="monthly")

    _put(p, {s1.id: "0.6", s2.id: "0.4"}, apply_at="next_rebalance")
    first = AllocationChange.objects.get(portfolio=p, strategy=s1, status="pending")
    res = _put(p, {s1.id: "0.3", s2.id: "0.4"}, apply_at="next_rebalance")
    assert res.data["changed"] == 1  # s2 coincide con su pendiente: no se toca

    first.refresh_from_db()
    assert first.status == "superseded" and first.resolved_at is not None
    pending = AllocationChange.objects.filter(portfolio=p, status="pending")
    assert {(c.strategy_id, c.new_weight) for c in pending} == {(s1.id, D("0.3")), (s2.id, D("0.4"))}

    # Un cambio inmediato también reemplaza al pendiente de esa estrategia.
    _put(p, {s1.id: "0.2"})
    assert not AllocationChange.objects.filter(portfolio=p, strategy=s1, status="pending").exists()
    assert _weights(p)[s1.id] == D("0.2")


@pytest.mark.django_db
def test_pending_changes_count_towards_the_100_percent_limit():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="monthly")
    _put(p, {s1.id: "0.3", s2.id: "0.7"}, apply_at="next_rebalance")
    # Inmediato s1 0.5 -> 0.6: hoy s1 0.6 + s2 vigente 0.5 = 110% -> rechazado
    assert _put(p, {s1.id: "0.6"}).status_code == 400
    # s1 0.3 inmediato: hoy 80%, con el pendiente de s2 (0.7) => 100% -> válido
    assert _put(p, {s1.id: "0.3"}).status_code == 200


@pytest.mark.django_db
def test_cancel_pending_changes():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="monthly")
    _put(p, {s1.id: "0.6", s2.id: "0.4"}, apply_at="next_rebalance")
    c1 = AllocationChange.objects.get(portfolio=p, strategy=s1)

    client = _client(p)
    res = client.post(f"/api/v1/portfolios/{p.id}/allocation-changes/cancel/", {"ids": [c1.id]}, format="json")
    assert res.status_code == 200 and res.data["cancelled"] == 1
    assert [c["strategy"] for c in res.data["pending_changes"]] == [s2.id]

    res = client.post(f"/api/v1/portfolios/{p.id}/allocation-changes/cancel/", {}, format="json")
    assert res.data["cancelled"] == 1
    assert not AllocationChange.objects.filter(portfolio=p, status="pending").exists()
    assert apply_pending_allocation_changes(p, date.today(), force=True) == []
    assert _weights(p) == {s1.id: D("0.5"), s2.id: D("0.5")}


@pytest.mark.django_db
def test_pending_changes_are_exposed_in_portfolio_and_endpoint():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="monthly")
    _put(p, {s1.id: "0.6", s2.id: "0.4"}, apply_at="next_rebalance")
    client = _client(p)

    data = client.get(f"/api/v1/portfolios/{p.id}/").data["pending_allocation_changes"]
    assert len(data["pending_changes"]) == 2
    assert data["apply_trigger"] == "portfolio_rebalance"

    res = client.get(f"/api/v1/portfolios/{p.id}/allocation-changes/?history=1")
    assert len(res.data["pending_changes"]) == 2 and len(res.data["history"]) == 2


# ---------- frecuencia never ----------

@pytest.mark.django_db
def test_never_frequency_rejects_next_rebalance():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="never")
    res = _put(p, {s1.id: "0.7", s2.id: "0.3"}, apply_at="next_rebalance")
    assert res.status_code == 400
    assert not AllocationChange.objects.filter(portfolio=p).exists()
    assert _put(p, {s1.id: "0.7", s2.id: "0.3"}, apply_at="next_session").status_code == 200


@pytest.mark.django_db
def test_invalid_apply_at_is_rejected():
    p, (s1, *_), _ = _two_bots()
    assert _put(p, {s1.id: "0.4"}, apply_at="tomorrow").status_code == 400


@pytest.mark.django_db
def test_pending_changes_apply_with_manual_rebalance_when_frequency_is_never():
    p, (s1, *_), (s2, *_) = _two_bots(rebalance_frequency="monthly")
    _put(p, {s1.id: "0.7", s2.id: "0.3"}, apply_at="next_rebalance")
    p.rebalance_frequency = "never"
    p.save()
    assert estimated_apply_date(p) == (None, "manual_rebalance_required")

    _free_today(p)
    with dates(False, False):
        tasks._orchestrate_portfolio_runs()  # never y sin rebalanceo manual: sigue pendiente
    assert _weights(p)[s1.id] == D("0.5")

    p.rebalance_pending = True
    p.save()
    assert estimated_apply_date(p)[1] == "manual_rebalance"
    _free_today(p)
    with dates(False, False):
        tasks._orchestrate_portfolio_runs()
    run = RebalanceRun.objects.filter(portfolio=p).order_by("-id").first()
    p.refresh_from_db()
    assert _weights(p) == {s1.id: D("0.7"), s2.id: D("0.3")}
    assert not p.rebalance_pending
    assert run.decisions["portfolio_reset"] == "manual_rebalance"


# ---------- modelo y fecha estimada ----------

@pytest.mark.django_db
def test_allocation_change_cannot_be_deleted():
    p, (s1, *_), _ = _two_bots()
    _put(p, {s1.id: "0.4"})
    with pytest.raises(ValidationError):
        AllocationChange.objects.first().delete()


@pytest.mark.django_db
@pytest.mark.parametrize("freq", ["weekly", "monthly", "quarterly", "quarterly_earnings"])
def test_next_rebalance_date_matches_is_last_business_day(freq):
    from types import SimpleNamespace
    portfolio = SimpleNamespace(rebalance_frequency=freq)
    start = date(2026, 11, 2)
    nxt = next_portfolio_rebalance_date(portfolio, start)
    assert nxt is not None and is_last_business_day(nxt, frequency=freq)
    if freq in ("weekly", "monthly"):
        d = start
        while d < nxt:
            assert not is_last_business_day(d, frequency=freq)
            d += timedelta(days=1)
