"""
Core 24/7 execution engine for TF_210_ATRSL on Binance USD-M Perpetual Futures.
Implements:
  - reconcile_portfolio_state(): SL detection, naked-position SL repair, Paper SL/funding sim, DD alerts.
  - run_8h_preclose_cycle_for_portfolio(): idempotent HH:57 UTC pre-close signal evaluation & order dispatch.
  - pause_and_flatten_portfolio(): emergency Kill-Switch ("Pause & Flatten All").
"""
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone as dt_timezone
from decimal import Decimal
from typing import Dict, List, Optional

from django.db import transaction
from django.utils import timezone

from apps.crypto_perps.adapters import (
    BaseExecutionAdapter,
    PAPER_SLIPPAGE,
    PAPER_TAKER_FEE,
    get_execution_adapter,
)
from apps.crypto_perps.marketdata import current_8h_bar_open_time, load_candles_dataframe
from apps.crypto_perps.models import (
    CryptoCandle,
    CryptoCashFlow,
    CryptoCycleRun,
    CryptoEquitySnapshot,
    CryptoOrder,
    CryptoPortfolio,
    CryptoPortfolioSymbol,
    CryptoTrade,
)
from apps.crypto_perps.quant import (
    TF_210_ATRSL_PARAMS,
    compute_portfolio_weights,
    evaluate_latest_signal,
    evaluate_smart_cold_start,
    quantize_quantity,
    quantize_stop_price,
)
from apps.notifications.telegram import send_to_telegram
from core.locks import redis_lock

logger = logging.getLogger(__name__)

SL_ATR_MULT = Decimal(str(TF_210_ATRSL_PARAMS["sl_atr_mult"]))
MIN_WARMUP_BARS = int(TF_210_ATRSL_PARAMS["min_warmup_bars"])


def _notify_portfolio(portfolio: CryptoPortfolio, message: str) -> None:
    if not portfolio.telegram_enabled:
        return
    env_tag = portfolio.environment.upper()
    header = f"*[CRYPTO {env_tag}] {portfolio.name}*\n"
    send_to_telegram(header + message, chat_id=portfolio.telegram_chat_id or "")


def _calc_slippage_bps(decision_px: Decimal, fill_px: Decimal, side: str) -> Decimal:
    """Positive bps = worse than decision price (adverse slippage), negative = price improvement."""
    if decision_px <= 0:
        return Decimal("0")
    raw = (fill_px - decision_px) / decision_px
    if side.upper() == "SELL":
        raw = -raw
    return (raw * Decimal("10000")).quantize(Decimal("0.01"))


def _record_closed_trade(
    portfolio: CryptoPortfolio,
    ps: CryptoPortfolioSymbol,
    exit_price: Decimal,
    exit_fee: Decimal,
    exit_reason: str,
    exit_decision_price: Optional[Decimal] = None,
) -> CryptoTrade:
    side = int(ps.position)
    qty = ps.qty
    entry_px = ps.entry_price
    gross_pnl = Decimal(side) * qty * (exit_price - entry_px)
    entry_fee = ps.entry_fee_usdt if ps.entry_fee_usdt > 0 else (qty * entry_px * PAPER_TAKER_FEE)
    total_fees = entry_fee + exit_fee
    funding = ps.accumulated_funding_usdt
    net_pnl = gross_pnl - total_fees + funding
    notional = qty * entry_px
    ret_pct = (net_pnl / notional * Decimal("100")) if notional > 0 else Decimal("0")

    trade = CryptoTrade.objects.create(
        portfolio=portfolio,
        exchange_symbol=ps.exchange_symbol,
        side=side,
        qty=qty,
        entry_price=entry_px,
        exit_price=exit_price,
        entry_decision_price=entry_px,
        exit_decision_price=exit_decision_price,
        entry_time=ps.entry_time or timezone.now(),
        exit_time=timezone.now(),
        gross_pnl_usdt=gross_pnl,
        fees_usdt=total_fees,
        funding_usdt=funding,
        net_pnl_usdt=net_pnl,
        return_pct=ret_pct.quantize(Decimal("0.0001")),
        exit_reason=exit_reason,
    )
    if portfolio.environment == "paper_live_data":
        # Realized PnL - exit fee updates paper cash balance (entry fee was deducted on entry)
        portfolio.cash_balance_usdt = max(Decimal("0"), portfolio.cash_balance_usdt + gross_pnl - exit_fee)
        portfolio.save(update_fields=["cash_balance_usdt", "updated_at"])
    return trade


def _clear_symbol_position(ps: CryptoPortfolioSymbol, block_side: Optional[int] = None) -> None:
    if block_side == 1:
        ps.blocked_long_until_reset = True
    elif block_side == -1:
        ps.blocked_short_until_reset = True
    ps.position = 0
    ps.qty = Decimal("0")
    ps.entry_price = Decimal("0")
    ps.entry_fee_usdt = Decimal("0")
    ps.entry_atr = Decimal("0")
    ps.entry_notional_usdt = Decimal("0")
    ps.entry_time = None
    ps.sl_price = Decimal("0")
    ps.sl_order_id = ""
    ps.accumulated_funding_usdt = Decimal("0")
    ps.last_funding_applied_at = None
    ps.save()


def _place_sl_with_retry(
    adapter: BaseExecutionAdapter,
    portfolio: CryptoPortfolio,
    ps: CryptoPortfolioSymbol,
    cycle_run: Optional[CryptoCycleRun] = None,
) -> Optional[str]:
    """Places STOP_MARKET (MARK_PRICE, reduceOnly=True) with up to 2 attempts."""
    ex_sym = ps.exchange_symbol
    sl_side = "SELL" if ps.position == 1 else "BUY"
    cid = f"csl_{portfolio.id}_{ex_sym.symbol}_{uuid.uuid4().hex[:8]}"

    last_err = None
    for attempt in range(2):
        try:
            sl_info = adapter.place_stop_market(
                ex_sym=ex_sym,
                side=sl_side,
                stop_price=ps.sl_price,
                qty=ps.qty,
                client_order_id=f"{cid}_{attempt}",
            )
            CryptoOrder.objects.create(
                portfolio=portfolio,
                cycle_run=cycle_run,
                exchange_symbol=ex_sym,
                client_order_id=f"{cid}_{attempt}",
                exchange_order_id=sl_info.order_id,
                purpose="stop_loss",
                order_type="STOP_MARKET",
                side=sl_side,
                reduce_only=True,
                qty=ps.qty,
                stop_price=ps.sl_price,
                status="new",
            )
            ps.sl_order_id = sl_info.order_id
            ps.save(update_fields=["sl_order_id", "updated_at"])
            return sl_info.order_id
        except Exception as e:
            last_err = e
            logger.error(f"Attempt {attempt+1} failed placing SL for {portfolio.name}/{ex_sym.symbol}: {e}")
            time.sleep(0.5)

    # Anti-spam: alert Telegram at most once per hour for repeated SL errors on the same symbol
    diag = dict(ps.last_diagnostics or {})
    last_alert_iso = diag.get("last_sl_error_alert_at")
    should_alert = True
    if last_alert_iso:
        try:
            last_dt = datetime.fromisoformat(last_alert_iso)
            if timezone.now() - last_dt < timedelta(hours=1):
                should_alert = False
        except Exception:
            pass
    if should_alert:
        diag["last_sl_error_alert_at"] = timezone.now().isoformat()
        ps.last_diagnostics = diag
        ps.save(update_fields=["last_diagnostics", "updated_at"])
        _notify_portfolio(
            portfolio,
            f"🚨 *ERROR CRÍTICO SL*: No se pudo colocar `STOP_MARKET` en `{ex_sym.symbol}` @ `{ps.sl_price}`. "
            f"El Watchdog reintentará automáticamente (silenciado 1h para evitar spam). Error: `{last_err}`",
        )
    return None


def sync_binance_funding_and_transfers(
    portfolio: CryptoPortfolio,
    adapter: BaseExecutionAdapter,
) -> Dict:
    """
    Syncs real Binance USD-M Futures TRANSFER (deposits/withdrawals) and FUNDING_FEE
    income events idempotently via tranId into CryptoCashFlow.
    Adjusts `net_transfers_usdt` and `peak_equity_usdt` on deposits/withdrawals so
    external capital flows never distort Return % or trigger false Drawdown alerts.
    """
    if portfolio.environment == "paper_live_data":
        return {"new_transfers": 0, "new_funding_events": 0}

    last_flow = portfolio.cash_flows.order_by("-occurred_at").first()
    if last_flow:
        since_dt = max(portfolio.created_at, last_flow.occurred_at - timedelta(hours=1))
    else:
        since_dt = portfolio.created_at
    start_ms = int(since_dt.timestamp() * 1000)

    new_transfers = 0
    new_funding = 0
    transfer_delta = Decimal("0")

    # 1) External transfers into / out of Binance Futures wallet
    for ev in adapter.fetch_income_events("TRANSFER", start_time_ms=start_ms):
        asset = str(ev.get("asset", "USDT")).upper()
        if asset not in ("USDT", "USDC", "BUSD", "FDUSD"):
            continue
        amount = Decimal(str(ev.get("income", "0")))
        if amount == 0:
            continue
        ev_time = datetime.fromtimestamp(int(ev["time"]) / 1000.0, tz=dt_timezone.utc)
        if ev_time < portfolio.created_at:
            continue
        tran_id = str(ev.get("tranId") or f"tr_{ev['time']}_{amount}")
        flow_type = "deposit" if amount > 0 else "withdrawal"
        _, created = CryptoCashFlow.objects.get_or_create(
            portfolio=portfolio,
            flow_type=flow_type,
            tran_id=tran_id,
            defaults={
                "symbol": "",
                "amount_usdt": amount,
                "asset": asset,
                "occurred_at": ev_time,
                "raw": ev,
            },
        )
        if created:
            new_transfers += 1
            transfer_delta += amount
            label = "Depósito a Futuros" if amount > 0 else "Retiro de Futuros"
            _notify_portfolio(
                portfolio,
                f"💰 *TRANSFERENCIA DETECTADA ({label})*: `{amount:+.2f} {asset}` (`{ev_time.strftime('%Y-%m-%d %H:%M UTC')}`).\n"
                f"Peak equity y capital neto ajustados automáticamente.",
            )

    if transfer_delta != 0:
        portfolio.net_transfers_usdt += transfer_delta
        portfolio.peak_equity_usdt = max(Decimal("0"), portfolio.peak_equity_usdt + transfer_delta)
        portfolio.save(update_fields=["net_transfers_usdt", "peak_equity_usdt", "updated_at"])

    # 2) Real 8h FUNDING_FEE settlements attributed per symbol
    open_map = {
        ps.exchange_symbol.symbol: ps
        for ps in portfolio.symbols.select_related("exchange_symbol")
    }
    touched_ps = set()
    for ev in adapter.fetch_income_events("FUNDING_FEE", start_time_ms=start_ms):
        amount = Decimal(str(ev.get("income", "0")))
        if amount == 0:
            continue
        ev_time = datetime.fromtimestamp(int(ev["time"]) / 1000.0, tz=dt_timezone.utc)
        if ev_time < portfolio.created_at:
            continue
        sym = str(ev.get("symbol", "")).upper()
        tran_id = str(ev.get("tranId") or f"ff_{sym}_{ev['time']}_{amount}")
        _, created = CryptoCashFlow.objects.get_or_create(
            portfolio=portfolio,
            flow_type="funding_fee",
            tran_id=tran_id,
            defaults={
                "symbol": sym,
                "amount_usdt": amount,
                "asset": str(ev.get("asset", "USDT")).upper(),
                "occurred_at": ev_time,
                "raw": ev,
            },
        )
        if created:
            new_funding += 1
            ps = open_map.get(sym)
            if ps is not None and ps.position != 0:
                ps.accumulated_funding_usdt += amount
                ps.last_funding_applied_at = ev_time
                touched_ps.add(ps)

    for ps in touched_ps:
        ps.save(update_fields=["accumulated_funding_usdt", "last_funding_applied_at", "updated_at"])

    return {"new_transfers": new_transfers, "new_funding_events": new_funding}


def _reconcile_paper_intrabar_sl_and_funding(portfolio: CryptoPortfolio) -> Dict:
    """
    For paper_live_data portfolios:
      1) Checks if any open position hit its STOP_MARKET via mark price or recent candle High/Low.
      2) Applies newly settled 8h funding rates from closed CryptoCandles.
    """
    sl_hits = []
    funding_events = 0
    open_links = list(portfolio.symbols.exclude(position=0).select_related("exchange_symbol"))

    for ps in open_links:
        ex_sym = ps.exchange_symbol
        mark = ex_sym.last_mark_price
        entry_t = ps.entry_time or ps.updated_at

        # Check intrabar SL via mark price AND any candle after entry
        hit = False
        if ps.sl_price > 0:
            if ps.position == 1 and mark > 0 and mark <= ps.sl_price:
                hit = True
            elif ps.position == -1 and mark > 0 and mark >= ps.sl_price:
                hit = True
            else:
                recent = CryptoCandle.objects.filter(symbol=ex_sym, close_time__gt=entry_t).order_by("-open_time")[:2]
                for c in recent:
                    if ps.position == 1 and c.low <= ps.sl_price:
                        hit = True
                        break
                    if ps.position == -1 and c.high >= ps.sl_price:
                        hit = True
                        break

        if hit:
            exec_px = (
                ps.sl_price * (Decimal("1") - PAPER_SLIPPAGE)
                if ps.position == 1
                else ps.sl_price * (Decimal("1") + PAPER_SLIPPAGE)
            )
            exit_fee = ps.qty * exec_px * PAPER_TAKER_FEE
            side_was = int(ps.position)
            trade = _record_closed_trade(portfolio, ps, exec_px, exit_fee, exit_reason="sl", exit_decision_price=ps.sl_price)
            CryptoOrder.objects.filter(portfolio=portfolio, exchange_order_id=ps.sl_order_id).update(
                status="filled", fill_price=exec_px, fee_usdt=exit_fee
            )
            _clear_symbol_position(ps, block_side=side_was)
            sl_hits.append(ex_sym.symbol)
            _notify_portfolio(
                portfolio,
                f"🛑 *STOP LOSS EJECUTADO (Paper)* `{ex_sym.symbol}` ({'LONG' if side_was == 1 else 'SHORT'})\n"
                f"Salida: `{exec_px:.6f}` | PnL neto: `{trade.net_pnl_usdt:+.2f} USDT` (`{trade.return_pct:+.2f}%`)\n"
                f"Re-entrada bloqueada hasta reset de señal.",
            )
            continue

        # Apply any closed candle funding rate since entry / last funding applied
        since_t = ps.last_funding_applied_at or entry_t
        candles_with_funding = CryptoCandle.objects.filter(
            symbol=ex_sym, is_closed=True, close_time__gt=since_t
        ).exclude(funding_rate=0).order_by("open_time")
        for c in candles_with_funding:
            # Positive funding: Longs pay Shorts
            mark_notional = ps.qty * c.close
            funding_cash = -Decimal(ps.position) * mark_notional * c.funding_rate
            ps.accumulated_funding_usdt += funding_cash
            ps.last_funding_applied_at = c.close_time
            portfolio.cash_balance_usdt = max(Decimal("0"), portfolio.cash_balance_usdt + funding_cash)
            funding_events += 1
        if funding_events:
            ps.save(update_fields=["accumulated_funding_usdt", "last_funding_applied_at", "updated_at"])
            portfolio.save(update_fields=["cash_balance_usdt", "updated_at"])

    return {"sl_hits": sl_hits, "funding_events": funding_events}


def reconcile_portfolio_state(
    portfolio: CryptoPortfolio,
    adapter: Optional[BaseExecutionAdapter] = None,
    repair_missing_sl: bool = True,
) -> Dict:
    """
    Synchronizes DB state with the exchange (or Paper simulator):
      - Detects intrabar SL fills and sets blocked_*_until_reset = True.
      - Repairs any open position lacking an active STOP_MARKET ("naked position guard").
      - Updates wallet balance, MTM equity, peak_equity and checks DD alerts (-15% / -25%).
    """
    adapter = adapter or get_execution_adapter(portfolio)
    summary: Dict = {"sl_hits": [], "repaired_sls": [], "errors": []}

    if portfolio.environment == "paper_live_data":
        paper_res = _reconcile_paper_intrabar_sl_and_funding(portfolio)
        summary["sl_hits"] = paper_res["sl_hits"]
    else:
        inc_res = sync_binance_funding_and_transfers(portfolio, adapter)
        summary["new_transfers"] = inc_res["new_transfers"]
        summary["new_funding_events"] = inc_res["new_funding_events"]

        open_positions = adapter.fetch_open_positions()
        open_stops = adapter.fetch_open_stop_orders()

        for ps in portfolio.symbols.select_related("exchange_symbol"):
            sym = ps.exchange_symbol.symbol
            ex_pos = open_positions.get(sym)

            # Case 1: DB thinks we are open, but exchange is FLAT -> SL hit (or manual close)
            if ps.position != 0 and ex_pos is None:
                side_was = int(ps.position)
                close_side = "SELL" if side_was == 1 else "BUY"
                sl_exec = adapter.fetch_order_execution(sym, ps.sl_order_id) if ps.sl_order_id else None
                if sl_exec and sl_exec.fill_price > 0:
                    actual_exit_px = sl_exec.fill_price
                    actual_exit_fee = sl_exec.fee_usdt
                else:
                    actual_exit_px = ps.sl_price if ps.sl_price > 0 else (ps.exchange_symbol.last_mark_price or ps.entry_price)
                    actual_exit_fee = ps.qty * actual_exit_px * PAPER_TAKER_FEE

                trade = _record_closed_trade(
                    portfolio, ps, actual_exit_px, actual_exit_fee, exit_reason="sl", exit_decision_price=ps.sl_price
                )
                if ps.sl_order_id:
                    slip_bps = _calc_slippage_bps(ps.sl_price, actual_exit_px, close_side) if ps.sl_price > 0 else None
                    CryptoOrder.objects.filter(portfolio=portfolio, exchange_order_id=ps.sl_order_id).update(
                        status="filled",
                        fill_price=actual_exit_px,
                        fee_usdt=actual_exit_fee,
                        slippage_bps=slip_bps,
                    )
                _clear_symbol_position(ps, block_side=side_was)
                summary["sl_hits"].append(sym)
                _notify_portfolio(
                    portfolio,
                    f"🛑 *STOP LOSS / CIERRE DETECTADO* en `{sym}` ({'LONG' if side_was == 1 else 'SHORT'})\n"
                    f"Fill real: `{actual_exit_px:.6f}` | Fee: `-{actual_exit_fee:.4f}` | PnL neto: `{trade.net_pnl_usdt:+.2f} USDT` (`{trade.return_pct:+.2f}%`)\n"
                    f"Bloqueado hasta reset de señal.",
                )
                continue

            # Case 2: Exchange has an open position -> verify exact entry_price & STOP_MARKET protection
            if ex_pos is not None:
                ex_side = 1 if ex_pos.position_amt > 0 else -1
                ex_qty = abs(ex_pos.position_amt)
                changed = False
                if ps.position != ex_side or ps.qty != ex_qty:
                    ps.position = ex_side
                    ps.qty = ex_qty
                    changed = True
                if ex_pos.entry_price > 0 and ps.entry_price != ex_pos.entry_price:
                    ps.entry_price = ex_pos.entry_price
                    ps.entry_notional_usdt = ex_qty * ex_pos.entry_price
                    changed = True

                sym_stops = open_stops.get(sym, [])
                if sym_stops:
                    if ps.sl_order_id != sym_stops[0].order_id:
                        ps.sl_order_id = sym_stops[0].order_id
                        ps.sl_price = sym_stops[0].stop_price
                        changed = True
                elif repair_missing_sl and portfolio.trading_enabled:
                    # Naked position guard! Place missing STOP_MARKET immediately
                    if ps.sl_price <= 0:
                        atr = ps.entry_atr if ps.entry_atr > 0 else (ps.entry_price * Decimal("0.03"))
                        ps.sl_price = quantize_stop_price(
                            ps.entry_price, atr, ps.position, SL_ATR_MULT, ps.exchange_symbol.tick_size
                        )
                    ps.save()
                    order_id = _place_sl_with_retry(adapter, portfolio, ps)
                    if order_id:
                        summary["repaired_sls"].append(sym)
                        _notify_portfolio(
                            portfolio,
                            f"🛡️ *SL REPARADO (Naked Position Guard)* en `{sym}` @ `{ps.sl_price}` (Order `{order_id}`).",
                        )
                    changed = False

                if changed:
                    ps.save()

    # Sync balance & equity + peak equity + DD alerts
    bal = adapter.fetch_balance()
    portfolio.cash_balance_usdt = bal.wallet_balance_usdt
    portfolio.equity_usdt = bal.equity_usdt
    if bal.equity_usdt > portfolio.peak_equity_usdt:
        portfolio.peak_equity_usdt = bal.equity_usdt
    portfolio.last_synced_at = timezone.now()
    portfolio.last_health = {
        "ok": True,
        "checked_at": timezone.now().isoformat(),
        "available_balance_usdt": float(bal.available_balance_usdt),
        "unrealized_pnl_usdt": float(bal.unrealized_pnl_usdt),
    }

    dd = portfolio.current_drawdown_pct
    dd_lvl = 2 if dd >= float(portfolio.dd_scale_2) else (1 if dd >= float(portfolio.dd_scale_1) else 0)
    if dd_lvl > portfolio.last_dd_alert_level:
        _notify_portfolio(
            portfolio,
            f"⚠️ *ALERTA DRAWDOWN NIVEL {dd_lvl}*: DD actual `-{dd*100:.2f}%` "
            f"(Equity `{bal.equity_usdt:.2f} USDT` vs Peak `{portfolio.peak_equity_usdt:.2f} USDT`).",
        )
    portfolio.last_dd_alert_level = dd_lvl
    portfolio.save(
        update_fields=[
            "cash_balance_usdt",
            "equity_usdt",
            "peak_equity_usdt",
            "last_synced_at",
            "last_health",
            "last_dd_alert_level",
            "updated_at",
        ]
    )
    summary["equity_usdt"] = float(bal.equity_usdt)
    summary["drawdown_pct"] = round(dd * 100.0, 2)
    return summary


def run_8h_preclose_cycle_for_portfolio(
    portfolio: CryptoPortfolio,
    bar_open_time=None,
    adapter: Optional[BaseExecutionAdapter] = None,
    force: bool = False,
) -> CryptoCycleRun:
    """
    Executes the full TF_210_ATRSL pre-close cycle (HH:57 UTC) for a single CryptoPortfolio:
      1) Reconcile positions & SLs (detect SL hits -> set blocked_*_until_reset).
      2) Compute indicators on 8h candles (including live 99.6% forming bar) & reset blocks.
      3) Execute signal exits (cancel SL -> MARKET reduceOnly=True).
      4) Compute portfolio weights (equal_weight / vol_target / vol_target_dd) and execute
         entries for flat active symbols (applying Smart Cold-Start on first evaluation).
      5) Place STOP_MARKET (3.5 * ATR, MARK_PRICE, reduceOnly=True) & record snapshot.
    """
    bar_open = bar_open_time or current_8h_bar_open_time()
    lock_key = f"crypto:cycle:{portfolio.id}:{int(bar_open.timestamp())}"

    with redis_lock(lock_key, timeout=300, blocking_timeout=2) as acquired:
        if not acquired:
            existing = CryptoCycleRun.objects.filter(portfolio=portfolio, bar_open_time=bar_open).first()
            if existing:
                return existing
            return CryptoCycleRun.objects.create(
                portfolio=portfolio, bar_open_time=bar_open, status="skipped",
                actions_summary={"reason": "lock_held"},
            )

        existing = CryptoCycleRun.objects.filter(portfolio=portfolio, bar_open_time=bar_open).first()
        if existing and existing.status == "done" and not force:
            return existing

        cycle_run, _ = CryptoCycleRun.objects.update_or_create(
            portfolio=portfolio,
            bar_open_time=bar_open,
            defaults={"status": "running", "errors": []},
        )

        started = time.monotonic()
        adapter = adapter or get_execution_adapter(portfolio)
        actions: Dict[str, List] = {"sl_hits": [], "exits": [], "entries": [], "skipped": [], "cold_start_blocked": []}
        errors: List[str] = []

        try:
            # 1) Sync exchange / paper state & balance
            rec = reconcile_portfolio_state(portfolio, adapter=adapter, repair_missing_sl=True)
            actions["sl_hits"] = rec.get("sl_hits", [])

            # 2) Load candles & evaluate signals for all active/closing_only symbols
            links = list(
                portfolio.symbols.filter(status__in=["active", "closing_only"])
                .select_related("exchange_symbol")
                .order_by("exchange_symbol__symbol")
            )
            snapshots = {}
            close_series_map = {}

            for ps in links:
                sym = ps.exchange_symbol.symbol
                df = load_candles_dataframe(ps.exchange_symbol, limit=500)
                if len(df) < MIN_WARMUP_BARS:
                    actions["skipped"].append(f"{sym}:warmup({len(df)}<{MIN_WARMUP_BARS})")
                    continue
                snap = evaluate_latest_signal(df)
                if snap is None:
                    actions["skipped"].append(f"{sym}:signal_none")
                    continue
                snapshots[sym] = snap
                if ps.status == "active":
                    close_series_map[sym] = df["Close"]

                # Reset SL / Cold-Start re-entry blocks when old signal turns False
                block_changed = False
                if not snap.cond_signal_long and ps.blocked_long_until_reset:
                    ps.blocked_long_until_reset = False
                    block_changed = True
                if not snap.cond_signal_short and ps.blocked_short_until_reset:
                    ps.blocked_short_until_reset = False
                    block_changed = True

                ps.last_diagnostics = {
                    **snap.to_diagnostics(),
                    "evaluated_at": timezone.now().isoformat(),
                    "bar_open_time": bar_open.isoformat(),
                }
                if block_changed:
                    ps.save(update_fields=["blocked_long_until_reset", "blocked_short_until_reset", "last_diagnostics", "updated_at"])
                else:
                    ps.save(update_fields=["last_diagnostics", "updated_at"])

            # 3) Evaluate Signal Exits (allowed even if status=='closing_only' or trading_enabled==False for safety? No: only when trading_enabled)
            if portfolio.trading_enabled:
                for ps in links:
                    sym = ps.exchange_symbol.symbol
                    snap = snapshots.get(sym)
                    if snap is None or ps.position == 0:
                        continue

                    should_exit = (ps.position == 1 and snap.cond_out_long) or (ps.position == -1 and snap.cond_out_short)
                    if not should_exit:
                        continue

                    try:
                        if ps.sl_order_id:
                            adapter.cancel_stop_order(sym, ps.sl_order_id)
                            CryptoOrder.objects.filter(portfolio=portfolio, exchange_order_id=ps.sl_order_id).update(status="cancelled")

                        close_side = "SELL" if ps.position == 1 else "BUY"
                        decision_px = Decimal(str(snap.close))
                        cid = f"cexit_{portfolio.id}_{sym}_{uuid.uuid4().hex[:8]}"
                        fill = adapter.place_market_order(
                            ex_sym=ps.exchange_symbol,
                            side=close_side,
                            qty=ps.qty,
                            reduce_only=True,
                            decision_price=decision_px,
                            client_order_id=cid,
                        )
                        slip_bps = _calc_slippage_bps(decision_px, fill.fill_price, close_side)
                        CryptoOrder.objects.create(
                            portfolio=portfolio,
                            cycle_run=cycle_run,
                            exchange_symbol=ps.exchange_symbol,
                            client_order_id=cid,
                            exchange_order_id=fill.exchange_order_id,
                            purpose="exit_signal",
                            order_type="MARKET",
                            side=close_side,
                            reduce_only=True,
                            qty=fill.qty,
                            decision_price=decision_px,
                            fill_price=fill.fill_price,
                            fee_usdt=fill.fee_usdt,
                            slippage_bps=slip_bps,
                            status=fill.status,
                            raw_response=fill.raw,
                        )
                        trade = _record_closed_trade(
                            portfolio, ps, fill.fill_price, fill.fee_usdt, exit_reason="signal", exit_decision_price=decision_px
                        )
                        _clear_symbol_position(ps)
                        actions["exits"].append(
                            f"{sym} {'LONG' if trade.side == 1 else 'SHORT'} -> {trade.net_pnl_usdt:+.2f} USDT ({trade.return_pct:+.2f}%)"
                        )
                    except Exception as e:
                        err = f"Exit error {sym}: {e}"
                        logger.exception(err)
                        errors.append(err)

            # Refresh balance after exits before sizing entries
            bal = adapter.fetch_balance()
            portfolio.cash_balance_usdt = bal.wallet_balance_usdt
            portfolio.equity_usdt = bal.equity_usdt
            if bal.equity_usdt > portfolio.peak_equity_usdt:
                portfolio.peak_equity_usdt = bal.equity_usdt
            portfolio.save(update_fields=["cash_balance_usdt", "equity_usdt", "peak_equity_usdt", "updated_at"])

            # 4) Compute target weights & evaluate Entries (ONLY for active & flat symbols, 100% fixed once open)
            weight_res = compute_portfolio_weights(
                close_series_map=close_series_map,
                sizing_mode=portfolio.sizing_mode,
                target_annual_vol=float(portfolio.target_annual_vol),
                vol_lookback_bars=int(portfolio.vol_lookback_bars),
                max_asset_weight=float(portfolio.max_asset_weight),
                max_gross_leverage=float(portfolio.max_gross_leverage),
                current_equity=float(portfolio.equity_usdt),
                peak_equity=float(portfolio.peak_equity_usdt),
                dd_scale_1=float(portfolio.dd_scale_1),
                dd_scale_2=float(portfolio.dd_scale_2),
            )

            if portfolio.trading_enabled and portfolio.equity_usdt > 0:
                for ps in links:
                    sym = ps.exchange_symbol.symbol
                    if ps.status != "active" or ps.position != 0:
                        continue
                    snap = snapshots.get(sym)
                    if snap is None:
                        continue

                    # Apply Empirical Smart Cold-Start Filter on very first evaluation of this symbol
                    if not ps.cold_start_checked:
                        allowed, cs_reason = evaluate_smart_cold_start(
                            snap,
                            max_age_bars=int(portfolio.cold_start_max_age_bars),
                            max_ext_atr=float(portfolio.cold_start_max_ext_atr),
                        )
                        ps.cold_start_checked = True
                        diag = dict(ps.last_diagnostics or {})
                        diag["cold_start_decision"] = cs_reason
                        ps.last_diagnostics = diag
                        if not allowed:
                            if snap.active_side == 1:
                                ps.blocked_long_until_reset = True
                            elif snap.active_side == -1:
                                ps.blocked_short_until_reset = True
                            ps.save(update_fields=[
                                "cold_start_checked", "blocked_long_until_reset",
                                "blocked_short_until_reset", "last_diagnostics", "updated_at"
                            ])
                            actions["cold_start_blocked"].append(f"{sym}:{cs_reason}")
                            continue
                        ps.save(update_fields=["cold_start_checked", "last_diagnostics", "updated_at"])

                    want_long = snap.cond_signal_long and not ps.blocked_long_until_reset
                    want_short = snap.cond_signal_short and not ps.blocked_short_until_reset
                    if not (want_long ^ want_short):
                        continue

                    target_side = 1 if want_long else -1
                    w_i = weight_res.weights.get(sym, 0.0)
                    notional_usd = portfolio.equity_usdt * Decimal(str(w_i))
                    decision_px = Decimal(str(snap.close))
                    atr_dec = Decimal(str(snap.atr))

                    qty, skip_reason = quantize_quantity(
                        notional_usd=notional_usd,
                        price=decision_px,
                        step_size=ps.exchange_symbol.step_size,
                        min_notional=ps.exchange_symbol.min_notional,
                        min_qty=ps.exchange_symbol.min_qty,
                    )
                    if skip_reason:
                        actions["skipped"].append(f"{sym}:{skip_reason}")
                        continue

                    try:
                        order_side = "BUY" if target_side == 1 else "SELL"
                        cid = f"cent_{portfolio.id}_{sym}_{uuid.uuid4().hex[:8]}"
                        fill = adapter.place_market_order(
                            ex_sym=ps.exchange_symbol,
                            side=order_side,
                            qty=qty,
                            reduce_only=False,
                            decision_price=decision_px,
                            client_order_id=cid,
                        )
                        slip_bps = _calc_slippage_bps(decision_px, fill.fill_price, order_side)
                        CryptoOrder.objects.create(
                            portfolio=portfolio,
                            cycle_run=cycle_run,
                            exchange_symbol=ps.exchange_symbol,
                            client_order_id=cid,
                            exchange_order_id=fill.exchange_order_id,
                            purpose="entry",
                            order_type="MARKET",
                            side=order_side,
                            reduce_only=False,
                            qty=fill.qty,
                            decision_price=decision_px,
                            fill_price=fill.fill_price,
                            fee_usdt=fill.fee_usdt,
                            slippage_bps=slip_bps,
                            status=fill.status,
                            raw_response=fill.raw,
                        )
                        if portfolio.environment == "paper_live_data":
                            portfolio.cash_balance_usdt = max(Decimal("0"), portfolio.cash_balance_usdt - fill.fee_usdt)
                            portfolio.save(update_fields=["cash_balance_usdt", "updated_at"])

                        sl_px = quantize_stop_price(
                            entry_price=fill.fill_price,
                            atr=atr_dec,
                            side=target_side,
                            sl_atr_mult=SL_ATR_MULT,
                            tick_size=ps.exchange_symbol.tick_size,
                        )
                        ps.position = target_side
                        ps.qty = fill.qty
                        ps.entry_price = fill.fill_price
                        ps.entry_fee_usdt = fill.fee_usdt
                        ps.entry_atr = atr_dec
                        ps.entry_notional_usdt = fill.qty * fill.fill_price
                        ps.entry_time = timezone.now()
                        ps.sl_price = sl_px
                        ps.accumulated_funding_usdt = Decimal("0")
                        ps.last_funding_applied_at = timezone.now()
                        ps.save()

                        # Immediately place catastrophic STOP_MARKET (MARK_PRICE, reduceOnly=True)
                        _place_sl_with_retry(adapter, portfolio, ps, cycle_run=cycle_run)
                        actions["entries"].append(
                            f"{sym} {'LONG' if target_side == 1 else 'SHORT'} qty={fill.qty} @ {fill.fill_price:.5f} (SL={sl_px}, slip={slip_bps:+.1f}bps)"
                        )
                    except Exception as e:
                        err = f"Entry error {sym}: {e}"
                        logger.exception(err)
                        errors.append(err)

            # 5) Final Equity Snapshot
            final_bal = adapter.fetch_balance()
            open_links = list(portfolio.symbols.exclude(position=0).select_related("exchange_symbol"))
            gross_notional = sum(
                (ps.qty * (ps.exchange_symbol.last_mark_price or ps.entry_price) for ps in open_links),
                Decimal("0"),
            )
            CryptoEquitySnapshot.objects.create(
                portfolio=portfolio,
                timestamp=timezone.now(),
                equity_usdt=final_bal.equity_usdt,
                cash_balance_usdt=final_bal.wallet_balance_usdt,
                unrealized_pnl_usdt=final_bal.unrealized_pnl_usdt,
                gross_notional_usdt=gross_notional,
                drawdown_pct=Decimal(str(round(portfolio.current_drawdown_pct, 4))),
                open_positions_count=len(open_links),
                source="cycle_8h",
            )

            if errors:
                cycle_run.status = "failed"
            elif not portfolio.trading_enabled:
                # Never mark a paused preview run as "done" so that activating trading before
                # HH:57 UTC still lets the real scheduled 8h pre-close cycle execute.
                cycle_run.status = "skipped"
                actions["paused_preview"] = True
            else:
                cycle_run.status = "done"
            cycle_run.equity_usdt = final_bal.equity_usdt
            cycle_run.dd_scale = Decimal(str(weight_res.dd_scale))
            cycle_run.actions_summary = actions
            cycle_run.errors = errors
            cycle_run.duration_seconds = round(time.monotonic() - started, 3)
            cycle_run.save()

            if actions["entries"] or actions["exits"] or errors:
                lines = [
                    f"⏱️ *Ciclo 8h Pre-Cierre* (`{bar_open.strftime('%Y-%m-%d %H:%M UTC')}`)",
                    f"Equity: `{final_bal.equity_usdt:,.2f} USDT` | Posiciones: `{len(open_links)}` | DD: `-{portfolio.current_drawdown_pct*100:.2f}%`",
                ]
                if actions["exits"]:
                    lines.append("*Salidas:*\n" + "\n".join(f"• {x}" for x in actions["exits"]))
                if actions["entries"]:
                    lines.append("*Entradas:*\n" + "\n".join(f"• {x}" for x in actions["entries"]))
                if errors:
                    lines.append("*Errores:*\n" + "\n".join(f"• {e}" for e in errors))
                _notify_portfolio(portfolio, "\n".join(lines))

            return cycle_run

        except Exception as exc:
            logger.exception(f"Fatal error in 8h cycle for {portfolio.name}: {exc}")
            cycle_run.status = "failed"
            cycle_run.errors = errors + [f"{type(exc).__name__}: {exc}"]
            cycle_run.duration_seconds = round(time.monotonic() - started, 3)
            cycle_run.save()
            _notify_portfolio(portfolio, f"🚨 *FALLO EN CICLO 8H*: `{type(exc).__name__}: {exc}`")
            return cycle_run


def pause_and_flatten_portfolio(
    portfolio: CryptoPortfolio,
    adapter: Optional[BaseExecutionAdapter] = None,
) -> Dict:
    """
    Emergency Kill-Switch ("Pause & Flatten All"):
    Disables trading, cancels all active STOP_MARKET orders, closes every open position
    via MARKET reduceOnly=True, and notifies Telegram.
    """
    adapter = adapter or get_execution_adapter(portfolio)
    portfolio.trading_enabled = False
    portfolio.save(update_fields=["trading_enabled", "updated_at"])

    closed = []
    errors = []

    open_links = list(portfolio.symbols.exclude(position=0).select_related("exchange_symbol"))
    for ps in open_links:
        sym = ps.exchange_symbol.symbol
        try:
            if ps.sl_order_id:
                adapter.cancel_stop_order(sym, ps.sl_order_id)
                CryptoOrder.objects.filter(portfolio=portfolio, exchange_order_id=ps.sl_order_id).update(status="cancelled")

            close_side = "SELL" if ps.position == 1 else "BUY"
            ref_px = ps.exchange_symbol.last_mark_price or ps.entry_price
            cid = f"ckill_{portfolio.id}_{sym}_{uuid.uuid4().hex[:8]}"
            fill = adapter.place_market_order(
                ex_sym=ps.exchange_symbol,
                side=close_side,
                qty=ps.qty,
                reduce_only=True,
                decision_price=ref_px,
                client_order_id=cid,
            )
            CryptoOrder.objects.create(
                portfolio=portfolio,
                exchange_symbol=ps.exchange_symbol,
                client_order_id=cid,
                exchange_order_id=fill.exchange_order_id,
                purpose="kill_switch",
                order_type="MARKET",
                side=close_side,
                reduce_only=True,
                qty=fill.qty,
                decision_price=ref_px,
                fill_price=fill.fill_price,
                fee_usdt=fill.fee_usdt,
                status=fill.status,
                raw_response=fill.raw,
            )
            trade = _record_closed_trade(portfolio, ps, fill.fill_price, fill.fee_usdt, exit_reason="kill_switch")
            _clear_symbol_position(ps)
            closed.append(f"{sym}: {trade.net_pnl_usdt:+.2f} USDT")
        except Exception as e:
            errors.append(f"{sym}: {e}")
            logger.exception(f"Kill-switch error closing {sym}: {e}")

    bal = adapter.fetch_balance()
    portfolio.cash_balance_usdt = bal.wallet_balance_usdt
    portfolio.equity_usdt = bal.equity_usdt
    portfolio.save(update_fields=["cash_balance_usdt", "equity_usdt", "updated_at"])

    _notify_portfolio(
        portfolio,
        f"🚨 *KILL-SWITCH EJECUTADO (Pause & Flatten All)*\n"
        f"Posiciones cerradas: `{len(closed)}` | Errores: `{len(errors)}` | Equity: `{bal.equity_usdt:,.2f} USDT`",
    )
    return {"trading_enabled": False, "closed": closed, "errors": errors, "equity_usdt": float(bal.equity_usdt)}
