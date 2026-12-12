"""
Integration tests for apps.crypto_perps state machine, SL repair watchdog,
Smart Cold-Start, Kill-Switch, and staff-only DRF endpoints.
"""
from datetime import datetime, timedelta, timezone as dt_timezone
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pytest
from django.contrib.auth import get_user_model
from rest_framework.test import APIClient

from apps.crypto_perps.adapters import (
    BaseExecutionAdapter,
    AccountBalanceInfo,
    ExchangePositionInfo,
    ExchangeStopOrderInfo,
    FillResult,
)
from apps.crypto_perps.engine import (
    pause_and_flatten_portfolio,
    reconcile_portfolio_state,
    run_8h_preclose_cycle_for_portfolio,
)
from apps.crypto_perps.models import (
    CryptoCandle,
    CryptoCashFlow,
    CryptoExchangeSymbol,
    CryptoOrder,
    CryptoPortfolio,
    CryptoPortfolioSymbol,
    CryptoTrade,
)

User = get_user_model()


def _seed_trending_candles(ex_sym: CryptoExchangeSymbol, n: int = 420, trend: str = "up_fresh"):
    """
    Creates n deterministic 8h candles:
      - 'up_fresh': flat/down then sharp fresh rally at the very end (age <= 10, unextended)
      - 'up_mature': steady long uptrend for 100+ bars (age > 25 -> blocked by Smart Cold-Start)
      - 'down_break': drops sharply so cond_signal_long turns False
    """
    start = datetime(2025, 1, 1, 0, 0, tzinfo=dt_timezone.utc)
    if trend == "up_fresh":
        # 390 bars mildly drifting down, then 25 bars rallying cleanly so DEMA42 crosses above DEMA210 recently
        prices = np.concatenate([
            np.linspace(120.0, 95.0, n - 12),
            np.linspace(96.0, 118.0, 12),
        ])
    elif trend == "up_mature":
        prices = np.linspace(50.0, 220.0, n)
    else:
        prices = np.concatenate([
            np.linspace(100.0, 130.0, n - 30),
            np.linspace(128.0, 70.0, 30),
        ])

    objs = []
    for i in range(n):
        t0 = start + timedelta(hours=8 * i)
        t1 = t0 + timedelta(hours=8) - timedelta(milliseconds=1)
        c = float(prices[i])
        o = float(prices[i - 1]) if i > 0 else c
        h = max(o, c) * 1.01
        l = min(o, c) * 0.99
        objs.append(
            CryptoCandle(
                symbol=ex_sym,
                open_time=t0,
                close_time=t1,
                open=Decimal(f"{o:.4f}"),
                high=Decimal(f"{h:.4f}"),
                low=Decimal(f"{l:.4f}"),
                close=Decimal(f"{c:.4f}"),
                volume=Decimal("1000000"),
                is_closed=(i < n - 1),
            )
        )
    CryptoCandle.objects.bulk_create(objs)
    ex_sym.warmup_bars = n - 1
    ex_sym.last_mark_price = Decimal(f"{prices[-1]:.4f}")
    ex_sym.save()
    return start + timedelta(hours=8 * (n - 1))


@pytest.mark.django_db
@patch("apps.crypto_perps.engine.send_to_telegram", return_value=True)
def test_paper_entry_sl_hit_reentry_block_and_kill_switch(_mock_tg):
    staff = User.objects.create_user(email="staff@test.com", username="staff", password="pw", is_staff=True)
    ex_sym = CryptoExchangeSymbol.objects.create(
        symbol="SOLUSDT", tier="CoreTrend", is_recommended=True,
        tick_size=Decimal("0.01"), step_size=Decimal("0.01"), min_qty=Decimal("0.01"), min_notional=Decimal("5"),
    )
    bar_t = _seed_trending_candles(ex_sym, n=420, trend="up_fresh")

    port = CryptoPortfolio.objects.create(
        user=staff, name="Paper Equal", environment="paper_live_data",
        sizing_mode="equal_weight", trading_enabled=True,
        initial_capital_usdt=Decimal("1000"), cash_balance_usdt=Decimal("1000"),
        equity_usdt=Decimal("1000"), peak_equity_usdt=Decimal("1000"),
    )
    ps = CryptoPortfolioSymbol.objects.create(portfolio=port, exchange_symbol=ex_sym, status="active", cold_start_checked=True)

    # 1) Pre-close cycle opens Long + places STOP_MARKET
    run1 = run_8h_preclose_cycle_for_portfolio(port, bar_open_time=bar_t)
    assert run1.status == "done"
    ps.refresh_from_db()
    assert ps.position == 1
    assert ps.qty > 0
    assert ps.sl_price > 0 and ps.sl_price < ps.entry_price
    assert ps.sl_order_id.startswith("paper_sl_")

    # 2) Simulate intrabar crash below SL -> reconcile triggers SL & sets blocked_long_until_reset=True
    ex_sym.last_mark_price = ps.sl_price - Decimal("1.00")
    ex_sym.save()
    rec = reconcile_portfolio_state(port)
    assert "SOLUSDT" in rec["sl_hits"]
    ps.refresh_from_db()
    assert ps.position == 0
    assert ps.blocked_long_until_reset is True
    assert CryptoTrade.objects.filter(portfolio=port, exit_reason="sl").count() == 1

    # 3) Next 8h cycle while signal is STILL Long -> MUST NOT re-enter due to blocked_long_until_reset
    run2 = run_8h_preclose_cycle_for_portfolio(port, bar_open_time=bar_t + timedelta(hours=8))
    assert run2.status == "done"
    ps.refresh_from_db()
    assert ps.position == 0
    assert ps.blocked_long_until_reset is True

    # 4) Open a fresh position & test Kill-Switch ("Pause & Flatten All")
    ps.blocked_long_until_reset = False
    ps.save()
    ex_sym.last_mark_price = Decimal("118.00")
    ex_sym.save()
    run_8h_preclose_cycle_for_portfolio(port, bar_open_time=bar_t + timedelta(hours=16))
    ps.refresh_from_db()
    assert ps.position == 1

    ks = pause_and_flatten_portfolio(port)
    port.refresh_from_db()
    ps.refresh_from_db()
    assert port.trading_enabled is False
    assert ps.position == 0
    assert len(ks["closed"]) == 1
    assert CryptoTrade.objects.filter(portfolio=port, exit_reason="kill_switch").count() == 1


@pytest.mark.django_db
@patch("apps.crypto_perps.engine.send_to_telegram", return_value=True)
def test_smart_cold_start_blocks_mature_overextended_trend(_mock_tg):
    staff = User.objects.create_user(email="cs@test.com", username="cs", password="pw", is_staff=True)
    ex_sym = CryptoExchangeSymbol.objects.create(
        symbol="ETHUSDT", tier="CoreTrend", is_recommended=True,
        tick_size=Decimal("0.01"), step_size=Decimal("0.001"), min_qty=Decimal("0.001"), min_notional=Decimal("20"),
    )
    bar_t = _seed_trending_candles(ex_sym, n=420, trend="up_mature")

    port = CryptoPortfolio.objects.create(
        user=staff, name="Cold Start Test", environment="paper_live_data",
        trading_enabled=True, initial_capital_usdt=Decimal("1000"),
        cash_balance_usdt=Decimal("1000"), equity_usdt=Decimal("1000"), peak_equity_usdt=Decimal("1000"),
    )
    ps = CryptoPortfolioSymbol.objects.create(
        portfolio=port, exchange_symbol=ex_sym, status="active", cold_start_checked=False
    )

    run = run_8h_preclose_cycle_for_portfolio(port, bar_open_time=bar_t)
    ps.refresh_from_db()
    assert run.status == "done"
    assert ps.cold_start_checked is True
    assert ps.position == 0
    assert ps.blocked_long_until_reset is True
    assert len(run.actions_summary["cold_start_blocked"]) == 1


class _MockNakedPositionAdapter(BaseExecutionAdapter):
    def __init__(self, portfolio):
        super().__init__(portfolio)
        self.placed_stops = []

    def ensure_symbol_settings(self, symbol: str) -> None:
        return None

    def fetch_balance(self) -> AccountBalanceInfo:
        return AccountBalanceInfo(Decimal("1000"), Decimal("1050"), Decimal("50"), Decimal("900"))

    def fetch_open_positions(self):
        return {
            "XRPUSDT": ExchangePositionInfo(
                symbol="XRPUSDT", position_amt=Decimal("100"),
                entry_price=Decimal("2.00"), unrealized_pnl=Decimal("50"),
                mark_price=Decimal("2.50"), liquidation_price=Decimal("0.50"),
            )
        }

    def fetch_open_stop_orders(self):
        return {}  # Simulate missing STOP_MARKET (naked position!)

    def place_stop_market(self, ex_sym, side, stop_price, qty, client_order_id):
        self.placed_stops.append((ex_sym.symbol, side, stop_price, qty))
        return ExchangeStopOrderInfo(ex_sym.symbol, "repaired_sl_999", side, stop_price, qty, "NEW")

    def place_market_order(self, *args, **kwargs):
        return FillResult("m1", Decimal("2.0"), Decimal("100"), Decimal("0.1"), "filled", {})

    def cancel_stop_order(self, symbol, order_id):
        return None


@pytest.mark.django_db
@patch("apps.crypto_perps.engine.send_to_telegram", return_value=True)
def test_watchdog_repairs_naked_position_without_sl(_mock_tg):
    staff = User.objects.create_user(email="wd@test.com", username="wd", password="pw", is_staff=True)
    ex_sym = CryptoExchangeSymbol.objects.create(symbol="XRPUSDT", tick_size=Decimal("0.0001"))
    port = CryptoPortfolio.objects.create(
        user=staff, name="Testnet Guard", environment="testnet", trading_enabled=True,
        initial_capital_usdt=Decimal("1000"), equity_usdt=Decimal("1000"), peak_equity_usdt=Decimal("1000"),
    )
    ps = CryptoPortfolioSymbol.objects.create(
        portfolio=port, exchange_symbol=ex_sym, status="active",
        position=1, qty=Decimal("100"), entry_price=Decimal("2.00"),
        entry_atr=Decimal("0.10"), sl_price=Decimal("1.65"), sl_order_id="old_sl",
    )

    mock_adapter = _MockNakedPositionAdapter(port)
    res = reconcile_portfolio_state(port, adapter=mock_adapter, repair_missing_sl=True)

    ps.refresh_from_db()
    assert "XRPUSDT" in res["repaired_sls"]
    assert len(mock_adapter.placed_stops) == 1
    assert ps.sl_order_id == "repaired_sl_999"
    assert CryptoOrder.objects.filter(portfolio=port, exchange_order_id="repaired_sl_999", purpose="stop_loss").exists()


@pytest.mark.django_db
def test_crypto_api_restricted_to_staff_and_supports_multiple_portfolios():
    regular = User.objects.create_user(email="user@test.com", username="user", password="pw", is_staff=False)
    staff = User.objects.create_user(email="admin@test.com", username="admin", password="pw", is_staff=True)

    client = APIClient()
    client.force_authenticate(user=regular)
    assert client.get("/api/v1/crypto/portfolios/").status_code == 403

    client.force_authenticate(user=staff)
    r1 = client.post(
        "/api/v1/crypto/portfolios/",
        {"name": "Paper Equal", "environment": "paper_live_data", "sizing_mode": "equal_weight", "initial_capital_usdt": "1000"},
        format="json",
    )
    r2 = client.post(
        "/api/v1/crypto/portfolios/",
        {"name": "Paper VolDD", "environment": "paper_live_data", "sizing_mode": "vol_target_dd", "initial_capital_usdt": "1000"},
        format="json",
    )
    assert r1.status_code == 201
    assert r2.status_code == 201
    listed = client.get("/api/v1/crypto/portfolios/").json()
    assert len(listed) == 2


class _MockLiveAccountingAdapter(BaseExecutionAdapter):
    def __init__(self, portfolio, now_ms: int):
        super().__init__(portfolio)
        self.now_ms = now_ms

    def ensure_symbol_settings(self, symbol: str) -> None:
        return None

    def fetch_balance(self) -> AccountBalanceInfo:
        # Wallet jumped by +500 deposit, minus SL loss & fees & funding
        return AccountBalanceInfo(Decimal("1460"), Decimal("1460"), Decimal("0"), Decimal("1460"))

    def fetch_open_positions(self):
        return {}  # Position closed by SL on Binance

    def fetch_open_stop_orders(self):
        return {}

    def fetch_order_execution(self, symbol: str, order_id: str):
        # Exact Binance SL fill at 1.6350 (with slippage vs 1.65) and real commission 0.0825 USDT
        return FillResult(
            exchange_order_id=order_id,
            fill_price=Decimal("1.6350"),
            qty=Decimal("100"),
            fee_usdt=Decimal("0.0825"),
            status="filled",
            raw={"avgPrice": "1.6350"},
        )

    def fetch_income_events(self, income_type: str, start_time_ms=None):
        if income_type == "TRANSFER":
            return [{"tranId": "tr_dep_1", "asset": "USDT", "income": "500.00", "time": self.now_ms + 5000}]
        if income_type == "FUNDING_FEE":
            return [{"tranId": "ff_xrp_1", "symbol": "XRPUSDT", "asset": "USDT", "income": "-1.25", "time": self.now_ms + 4000}]
        return []

    def place_market_order(self, *args, **kwargs):
        raise NotImplementedError

    def place_stop_market(self, *args, **kwargs):
        raise NotImplementedError

    def cancel_stop_order(self, symbol: str, order_id: str) -> None:
        return None


@pytest.mark.django_db
@patch("apps.crypto_perps.engine.send_to_telegram", return_value=True)
def test_live_reconcile_real_sl_fill_fees_funding_and_transfers(_mock_tg):
    staff = User.objects.create_user(email="liveacc@test.com", username="liveacc", password="pw", is_staff=True)
    ex_sym = CryptoExchangeSymbol.objects.create(symbol="XRPUSDT", tick_size=Decimal("0.0001"))
    port = CryptoPortfolio.objects.create(
        user=staff, name="Live Accounting", environment="live", trading_enabled=True,
        initial_capital_usdt=Decimal("1000"), cash_balance_usdt=Decimal("1000"),
        equity_usdt=Decimal("1000"), peak_equity_usdt=Decimal("1000"),
    )
    ps = CryptoPortfolioSymbol.objects.create(
        portfolio=port, exchange_symbol=ex_sym, status="active",
        position=1, qty=Decimal("100"), entry_price=Decimal("2.00"),
        entry_fee_usdt=Decimal("0.0900"), entry_atr=Decimal("0.10"),
        sl_price=Decimal("1.65"), sl_order_id="bin_sl_777",
    )
    CryptoOrder.objects.create(
        portfolio=port, exchange_symbol=ex_sym, client_order_id="csl_777",
        exchange_order_id="bin_sl_777", purpose="stop_loss", order_type="STOP_MARKET",
        side="SELL", reduce_only=True, qty=Decimal("100"), stop_price=Decimal("1.65"),
    )

    now_ms = int(port.created_at.timestamp() * 1000)
    adapter = _MockLiveAccountingAdapter(port, now_ms=now_ms)
    res = reconcile_portfolio_state(port, adapter=adapter)

    port.refresh_from_db()
    ps.refresh_from_db()
    assert res["new_transfers"] == 1
    assert res["new_funding_events"] == 1
    assert "XRPUSDT" in res["sl_hits"]

    # Transfer adjusted net_transfers and peak_equity (+500)
    assert port.net_transfers_usdt == Decimal("500.0000")
    assert port.peak_equity_usdt == Decimal("1500.0000")
    assert CryptoCashFlow.objects.filter(portfolio=port, flow_type="deposit").count() == 1
    assert CryptoCashFlow.objects.filter(portfolio=port, flow_type="funding_fee").count() == 1

    # Trade recorded exact Binance SL fill (1.6350), real entry+exit fees (0.09+0.0825), and real funding (-1.25)
    trade = CryptoTrade.objects.get(portfolio=port, exit_reason="sl")
    assert trade.exit_price == Decimal("1.6350")
    assert trade.fees_usdt == Decimal("0.1725")
    assert trade.funding_usdt == Decimal("-1.25")
    assert ps.blocked_long_until_reset is True

    # Running reconcile a second time is 100% idempotent (no duplicate cash flows)
    res2 = reconcile_portfolio_state(port, adapter=adapter)
    assert res2["new_transfers"] == 0
    assert res2["new_funding_events"] == 0
    assert CryptoCashFlow.objects.filter(portfolio=port).count() == 2


@pytest.mark.django_db
@patch("apps.crypto_perps.engine.send_to_telegram", return_value=True)
def test_paused_preview_cycle_does_not_block_scheduled_cycle_after_activation(_mock_tg):
    staff = User.objects.create_user(email="pause@test.com", username="pause", password="pw", is_staff=True)
    ex_sym = CryptoExchangeSymbol.objects.create(
        symbol="SOLUSDT", tier="CoreTrend", is_recommended=True,
        tick_size=Decimal("0.01"), step_size=Decimal("0.01"), min_qty=Decimal("0.01"), min_notional=Decimal("5"),
    )
    bar_t = _seed_trending_candles(ex_sym, n=420, trend="up_fresh")
    port = CryptoPortfolio.objects.create(
        user=staff, name="Pause Test", environment="paper_live_data",
        trading_enabled=False, initial_capital_usdt=Decimal("1000"),
        cash_balance_usdt=Decimal("1000"), equity_usdt=Decimal("1000"), peak_equity_usdt=Decimal("1000"),
    )
    ps = CryptoPortfolioSymbol.objects.create(portfolio=port, exchange_symbol=ex_sym, status="active", cold_start_checked=True)

    # 1) Manual preview while paused -> status must be "skipped", NOT "done"
    preview = run_8h_preclose_cycle_for_portfolio(port, bar_open_time=bar_t, force=True)
    assert preview.status == "skipped"
    ps.refresh_from_db()
    assert ps.position == 0

    # 2) Activate trading -> scheduled run (force=False) for SAME bar_open_time MUST execute and open position!
    port.trading_enabled = True
    port.save()
    scheduled = run_8h_preclose_cycle_for_portfolio(port, bar_open_time=bar_t, force=False)
    assert scheduled.status == "done"
    ps.refresh_from_db()
    assert ps.position == 1


@pytest.mark.django_db
@patch("apps.crypto_perps.engine.send_to_telegram", return_value=True)
def test_reconcile_always_syncs_exact_binance_entry_price_and_algo_stop_endpoint(_mock_tg):
    from apps.crypto_perps.binance_client import BinanceFuturesClient

    staff = User.objects.create_user(email="algo@test.com", username="algo", password="pw", is_staff=True)
    ex_sym = CryptoExchangeSymbol.objects.create(symbol="XRPUSDT", tick_size=Decimal("0.0001"))
    port = CryptoPortfolio.objects.create(
        user=staff, name="Algo Live", environment="live", trading_enabled=True,
        initial_capital_usdt=Decimal("1000"), equity_usdt=Decimal("1000"), peak_equity_usdt=Decimal("1000"),
    )
    # DB has slightly stale decision price (1.98), while Binance positionRisk has exact fill (2.00)
    ps = CryptoPortfolioSymbol.objects.create(
        portfolio=port, exchange_symbol=ex_sym, status="active",
        position=1, qty=Decimal("100"), entry_price=Decimal("1.98"),
        entry_atr=Decimal("0.10"), sl_price=Decimal("1.65"), sl_order_id="",
    )

    mock_adapter = _MockNakedPositionAdapter(port)
    reconcile_portfolio_state(port, adapter=mock_adapter, repair_missing_sl=True)
    ps.refresh_from_db()
    assert ps.entry_price == Decimal("2.00")

    # Verify BinanceFuturesClient uses /fapi/v1/algoOrder with CONDITIONAL + triggerPrice
    client = BinanceFuturesClient(api_key="k", api_secret="s", environment="live")
    captured = {}

    def fake_req(method, path, params=None, signed=False, max_retries=3):
        captured["method"] = method
        captured["path"] = path
        captured["params"] = params
        return {"algoId": 123456, "algoStatus": "WORKING"}

    client._request = fake_req
    res = client.place_stop_market_order(
        symbol="HYPEUSDT", side="BUY", stop_price=Decimal("70.844"), quantity=Decimal("2.56"), client_order_id="csl_1"
    )
    assert res["algoId"] == 123456
    assert captured["method"] == "POST"
    assert captured["path"] == "/fapi/v1/algoOrder"
    assert captured["params"]["algoType"] == "CONDITIONAL"
    assert captured["params"]["type"] == "STOP_MARKET"
    assert captured["params"]["triggerPrice"] == "70.844"
    assert captured["params"]["workingType"] == "MARK_PRICE"
    assert captured["params"]["reduceOnly"] == "true"
