"""
Services for CryptoBundle (Motores Inteligentes Crypto 24/7):
  - Client portfolio creation from a published CryptoBundle (100% black-box, paused by default).
  - Controlled propagation of Admin parameter updates & symbol rotations (with dry_run preview,
    supporting both safe `closing_only` transition and immediate `close_now` market flatten
    for removed symbols with open positions).
  - Daily real NAV index tracking (`CryptoBundleNavDaily`).
"""
import logging
import uuid
from datetime import timedelta
from decimal import Decimal
from typing import Callable, Dict, List, Optional

from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone

from apps.crypto_perps.adapters import BaseExecutionAdapter, get_execution_adapter
from apps.crypto_perps.engine import (
    _calc_slippage_bps,
    _clear_symbol_position,
    _record_closed_trade,
    reconcile_portfolio_state,
)
from apps.crypto_perps.models import (
    CryptoBundle,
    CryptoBundleNavDaily,
    CryptoCredential,
    CryptoEquitySnapshot,
    CryptoOrder,
    CryptoPortfolio,
    CryptoPortfolioSymbol,
)

logger = logging.getLogger(__name__)

CRYPTO_BUNDLE_TECHNICAL_FIELDS = (
    "strategy_code",
    "strategy_params",
    "sizing_mode",
    "nominal_leverage",
    "target_annual_vol",
    "vol_lookback_bars",
    "max_asset_weight",
    "max_gross_leverage",
    "dd_scale_1",
    "dd_scale_2",
    "cold_start_max_age_bars",
    "cold_start_max_ext_atr",
)


class CryptoBundleError(Exception):
    """Domain validation error for CryptoBundle creation or propagation."""


def _serialize_param_val(val):
    if isinstance(val, Decimal):
        return str(val)
    return val


def copy_bundle_params_to_portfolio(bundle: CryptoBundle, portfolio: CryptoPortfolio) -> Dict[str, Dict]:
    """
    Copies all technical parameters from `bundle` onto `portfolio` in-memory
    and returns a dict of `{field: {"old": old_val, "new": new_val}}` for changed fields.
    """
    diffs: Dict[str, Dict] = {}
    for field in CRYPTO_BUNDLE_TECHNICAL_FIELDS:
        new_val = getattr(bundle, field)
        if isinstance(new_val, dict):
            new_val = dict(new_val)
        old_val = getattr(portfolio, field)
        if old_val != new_val:
            diffs[field] = {
                "old": _serialize_param_val(old_val),
                "new": _serialize_param_val(new_val),
            }
            setattr(portfolio, field, new_val)
    return diffs


def create_client_crypto_portfolio(
    *,
    user,
    bundle: CryptoBundle,
    name: str,
    environment: str = "paper_live_data",
    initial_capital_usdt: Decimal = Decimal("1000.0000"),
    credential: Optional[CryptoCredential] = None,
    adapter: Optional[BaseExecutionAdapter] = None,
) -> CryptoPortfolio:
    """
    Creates a client CryptoPortfolio in `managed_bundle` mode:
      - Enforces Plan limits (`allow_crypto`, `max_live_crypto_portfolios`, `max_paper_crypto_portfolios`).
      - Restricts client environments to `paper_live_data` or `live`.
      - Starts paused (`trading_enabled=False`) until the client explicitly activates the engine.
      - Copies all closed technical parameters & active `CryptoExchangeSymbol` universe from `bundle`.
    """
    if not bundle.is_active or (not bundle.is_published and not user.is_staff):
        raise CryptoBundleError("El Motor Inteligente seleccionado no está disponible.")

    bundle_symbols = list(bundle.symbols.all())
    if not bundle_symbols:
        raise CryptoBundleError("Este Motor Inteligente aún no tiene pares activos configurados.")

    if environment not in ("paper_live_data", "live"):
        raise CryptoBundleError("Modo inválido. Elige Paper (Simulado) o Binance Live.")

    if environment == "live":
        if credential is None or credential.user_id != user.id or credential.is_archived:
            raise CryptoBundleError("Para abrir un portafolio Binance Live debes conectar una credencial activa.")
        if credential.environment != "live":
            raise CryptoBundleError("La credencial seleccionada no corresponde a Binance Futures Live.")
    else:
        credential = None
        if initial_capital_usdt < Decimal("100"):
            raise CryptoBundleError("El capital virtual mínimo sugerido en modo Paper es 100 USDT.")

    clean_name = (name or "").strip() or f"{bundle.name} ({'Live' if environment == 'live' else 'Paper'})"

    with transaction.atomic():
        portfolio = CryptoPortfolio(
            user=user,
            name=clean_name,
            management_mode="managed_bundle",
            bundle=bundle,
            synced_bundle_version=bundle.version,
            environment=environment,
            credential=credential,
            trading_enabled=False,
            initial_capital_usdt=initial_capital_usdt,
            cash_balance_usdt=initial_capital_usdt,
            equity_usdt=initial_capital_usdt,
            peak_equity_usdt=initial_capital_usdt,
        )
        copy_bundle_params_to_portfolio(bundle, portfolio)
        try:
            portfolio.save()
        except ValidationError as exc:
            msg = "; ".join(exc.messages) if hasattr(exc, "messages") else str(exc)
            raise CryptoBundleError(msg) from exc

        for ex_sym in bundle_symbols:
            CryptoPortfolioSymbol.objects.create(
                portfolio=portfolio,
                exchange_symbol=ex_sym,
                status="active",
            )

    # For Live accounts, reconcile initial real USDT balance from Binance Futures
    if environment == "live":
        try:
            reconcile_portfolio_state(portfolio, adapter=adapter, repair_missing_sl=False)
            portfolio.refresh_from_db()
            if portfolio.equity_usdt > 0:
                portfolio.initial_capital_usdt = portfolio.equity_usdt
                portfolio.peak_equity_usdt = portfolio.equity_usdt
                portfolio.save(update_fields=["initial_capital_usdt", "peak_equity_usdt", "updated_at"])
        except Exception as e:
            logger.warning(f"Initial Binance balance sync warning for client portfolio {portfolio.id}: {e}")

    CryptoEquitySnapshot.objects.create(
        portfolio=portfolio,
        timestamp=timezone.now(),
        equity_usdt=portfolio.equity_usdt,
        cash_balance_usdt=portfolio.cash_balance_usdt,
        unrealized_pnl_usdt=Decimal("0"),
        gross_notional_usdt=Decimal("0"),
        drawdown_pct=Decimal("0"),
        open_positions_count=portfolio.symbols.exclude(position=0).count(),
        source="initial",
    )
    return portfolio


def _close_removed_symbol_immediately(
    portfolio: CryptoPortfolio,
    ps: CryptoPortfolioSymbol,
    adapter: BaseExecutionAdapter,
) -> str:
    """
    Cancels active STOP_MARKET and flattens `ps` immediately via MARKET reduceOnly=True,
    recording CryptoOrder + CryptoTrade and setting `ps.status = 'disabled'`.
    """
    sym = ps.exchange_symbol.symbol
    if ps.sl_order_id:
        adapter.cancel_stop_order(sym, ps.sl_order_id)
        CryptoOrder.objects.filter(portfolio=portfolio, exchange_order_id=ps.sl_order_id).update(status="cancelled")

    close_side = "SELL" if ps.position == 1 else "BUY"
    ref_px = ps.exchange_symbol.last_mark_price or ps.entry_price
    cid = f"crot_{portfolio.id}_{sym}_{uuid.uuid4().hex[:8]}"
    fill = adapter.place_market_order(
        ex_sym=ps.exchange_symbol,
        side=close_side,
        qty=ps.qty,
        reduce_only=True,
        decision_price=ref_px,
        client_order_id=cid,
    )
    slip_bps = _calc_slippage_bps(ref_px, fill.fill_price, close_side)
    CryptoOrder.objects.create(
        portfolio=portfolio,
        exchange_symbol=ps.exchange_symbol,
        client_order_id=cid,
        exchange_order_id=fill.exchange_order_id,
        purpose="exit_signal",
        order_type="MARKET",
        side=close_side,
        reduce_only=True,
        qty=fill.qty,
        decision_price=ref_px,
        fill_price=fill.fill_price,
        fee_usdt=fill.fee_usdt,
        slippage_bps=slip_bps,
        status=fill.status,
        raw_response=fill.raw,
    )
    trade = _record_closed_trade(
        portfolio,
        ps,
        fill.fill_price,
        fill.fee_usdt,
        exit_reason="manual",
        exit_decision_price=ref_px,
    )
    _clear_symbol_position(ps)
    ps.status = "disabled"
    ps.save(update_fields=["status", "updated_at"])

    bal = adapter.fetch_balance()
    portfolio.cash_balance_usdt = bal.wallet_balance_usdt
    portfolio.equity_usdt = bal.equity_usdt
    if bal.equity_usdt > portfolio.peak_equity_usdt:
        portfolio.peak_equity_usdt = bal.equity_usdt
    portfolio.save(update_fields=["cash_balance_usdt", "equity_usdt", "peak_equity_usdt", "updated_at"])
    return f"{sym}: {trade.net_pnl_usdt:+.2f} USDT"


def propagate_crypto_bundle_to_portfolios(
    bundle: CryptoBundle,
    *,
    dry_run: bool = False,
    removed_positions_action: str = "closing_only",
    adapter_factory: Optional[Callable[[CryptoPortfolio], BaseExecutionAdapter]] = None,
) -> Dict:
    """
    Propagates `bundle` technical parameters and symbol universe rotation to all subscribed
    portfolios (`management_mode='managed_bundle'`, `bundle=bundle`).

    `removed_positions_action`:
      - 'closing_only' (default): removed symbols with open positions (`position != 0`) switch to
        `status='closing_only'` so they exit cleanly via signal or SL; flat removed symbols switch
        to `status='disabled'`.
      - 'close_now': removed symbols with open positions are closed immediately via MARKET
        `reduceOnly=True` and moved to `status='disabled'`.
    """
    if removed_positions_action not in ("closing_only", "close_now"):
        raise CryptoBundleError("removed_positions_action debe ser 'closing_only' o 'close_now'.")

    target_symbols = {s.id: s for s in bundle.symbols.all()}
    if not target_symbols:
        raise CryptoBundleError("El Motor Inteligente debe tener al menos un símbolo activo antes de propagar.")

    portfolios = list(
        CryptoPortfolio.objects.filter(bundle=bundle, management_mode="managed_bundle")
        .select_related("user", "credential")
        .prefetch_related("symbols__exchange_symbol")
        .order_by("id")
    )

    portfolio_reports: List[Dict] = []
    totals = {
        "portfolios_total": len(portfolios),
        "portfolios_affected": 0,
        "symbols_activated": 0,
        "symbols_closing_only": 0,
        "symbols_closed_now": 0,
        "symbols_disabled_flat": 0,
        "open_removed_positions_count": 0,
        "errors": [],
    }

    for portfolio in portfolios:
        existing_by_ex_id = {ps.exchange_symbol_id: ps for ps in portfolio.symbols.all()}

        # Preview parameter diffs on an in-memory check before mutating
        param_diffs: Dict[str, Dict] = {}
        for field in CRYPTO_BUNDLE_TECHNICAL_FIELDS:
            b_val = getattr(bundle, field)
            p_val = getattr(portfolio, field)
            if p_val != b_val:
                param_diffs[field] = {
                    "old": _serialize_param_val(p_val),
                    "new": _serialize_param_val(b_val),
                }

        to_activate = []
        to_closing_only = []
        to_close_now = []
        to_disable_flat = []

        # 1) Symbols present in bundle.symbols -> must be active
        for ex_id, ex_sym in target_symbols.items():
            ps = existing_by_ex_id.get(ex_id)
            if ps is None or ps.status != "active":
                to_activate.append(ex_sym.symbol)

        # 2) Symbols currently on portfolio NOT in bundle.symbols -> rotate out
        for ex_id, ps in existing_by_ex_id.items():
            if ex_id in target_symbols:
                continue
            sym_code = ps.exchange_symbol.symbol
            if ps.position != 0:
                totals["open_removed_positions_count"] += 1
                if removed_positions_action == "close_now":
                    to_close_now.append(sym_code)
                else:
                    if ps.status != "closing_only":
                        to_closing_only.append(sym_code)
            else:
                if ps.status != "disabled":
                    to_disable_flat.append(sym_code)

        version_outdated = portfolio.synced_bundle_version != bundle.version
        is_affected = bool(
            param_diffs or to_activate or to_closing_only or to_close_now or to_disable_flat or version_outdated
        )
        if is_affected:
            totals["portfolios_affected"] += 1

        closed_details: List[str] = []
        port_errors: List[str] = []

        if not dry_run and is_affected:
            with transaction.atomic():
                copy_bundle_params_to_portfolio(bundle, portfolio)
                portfolio.synced_bundle_version = bundle.version
                update_fields = list(CRYPTO_BUNDLE_TECHNICAL_FIELDS) + ["synced_bundle_version", "updated_at"]
                portfolio.save(update_fields=update_fields)

                for ex_id, ex_sym in target_symbols.items():
                    ps = existing_by_ex_id.get(ex_id)
                    if ps is None:
                        CryptoPortfolioSymbol.objects.create(
                            portfolio=portfolio,
                            exchange_symbol=ex_sym,
                            status="active",
                        )
                    elif ps.status != "active":
                        ps.status = "active"
                        ps.save(update_fields=["status", "updated_at"])

                for ex_id, ps in existing_by_ex_id.items():
                    if ex_id in target_symbols:
                        continue
                    if ps.position == 0 and ps.status != "disabled":
                        ps.status = "disabled"
                        ps.save(update_fields=["status", "updated_at"])
                    elif ps.position != 0 and removed_positions_action == "closing_only" and ps.status != "closing_only":
                        ps.status = "closing_only"
                        ps.save(update_fields=["status", "updated_at"])

            # Execute immediate market closes outside the metadata atomic block so partial exchange fills are preserved
            if removed_positions_action == "close_now" and to_close_now:
                adapter = adapter_factory(portfolio) if adapter_factory else get_execution_adapter(portfolio)
                for ex_id, ps in existing_by_ex_id.items():
                    if ex_id in target_symbols or ps.position == 0:
                        continue
                    try:
                        detail = _close_removed_symbol_immediately(portfolio, ps, adapter)
                        closed_details.append(detail)
                    except Exception as e:
                        err_msg = f"{portfolio.name}/{ps.exchange_symbol.symbol}: {e}"
                        logger.exception(f"Error closing removed symbol during propagation: {err_msg}")
                        port_errors.append(err_msg)
                        totals["errors"].append(err_msg)
                        # Fallback to closing_only so it never opens new positions
                        ps.status = "closing_only"
                        ps.save(update_fields=["status", "updated_at"])

        totals["symbols_activated"] += len(to_activate)
        totals["symbols_closing_only"] += len(to_closing_only)
        totals["symbols_closed_now"] += len(to_close_now)
        totals["symbols_disabled_flat"] += len(to_disable_flat)

        portfolio_reports.append({
            "portfolio_id": portfolio.id,
            "portfolio_name": portfolio.name,
            "user_email": portfolio.user.email,
            "environment": portfolio.environment,
            "old_synced_version": portfolio.synced_bundle_version if dry_run else bundle.version,
            "new_synced_version": bundle.version,
            "affected": is_affected,
            "param_changes": param_diffs,
            "symbols_activated": sorted(to_activate),
            "symbols_closing_only": sorted(to_closing_only),
            "symbols_closed_now": sorted(to_close_now),
            "symbols_disabled_flat": sorted(to_disable_flat),
            "closed_details": closed_details,
            "errors": port_errors,
        })

    return {
        "bundle_id": bundle.id,
        "bundle_slug": bundle.slug,
        "bundle_version": bundle.version,
        "dry_run": dry_run,
        "removed_positions_action": removed_positions_action,
        **totals,
        "portfolios": portfolio_reports,
    }


def record_crypto_bundle_nav_daily(as_of_date=None) -> int:
    """
    Updates `CryptoBundleNavDaily` (base 100 index) for each active `CryptoBundle`
    using the average transfer-adjusted daily return across its active `managed_bundle` portfolios.
    """
    today = as_of_date or timezone.now().date()
    day_ago = timezone.now() - timedelta(hours=24)
    updated_count = 0

    for bundle in CryptoBundle.objects.filter(is_active=True).prefetch_related("symbols"):
        active_ports = list(
            CryptoPortfolio.objects.filter(
                bundle=bundle,
                management_mode="managed_bundle",
                trading_enabled=True,
                equity_usdt__gt=0,
            )
        )
        prev_row = (
            CryptoBundleNavDaily.objects.filter(bundle=bundle, date__lt=today)
            .order_by("-date")
            .first()
        )
        prev_nav = prev_row.nav if prev_row else Decimal("100.000000")
        prev_peak = prev_row.peak_nav if prev_row else Decimal("100.000000")

        port_returns: List[Decimal] = []
        for p in active_ports:
            ref_snap = (
                p.equity_snapshots.filter(timestamp__lte=day_ago)
                .order_by("-timestamp")
                .first()
            ) or p.equity_snapshots.order_by("timestamp").first()
            if not ref_snap or ref_snap.equity_usdt <= 0:
                continue
            # Adjust for any external deposits/withdrawals since ref_snap
            net_flows_since = sum(
                (
                    cf.amount_usdt
                    for cf in p.cash_flows.filter(
                        flow_type__in=["deposit", "withdrawal"],
                        occurred_at__gt=ref_snap.timestamp,
                    )
                ),
                Decimal("0"),
            )
            adj_curr = p.equity_usdt - net_flows_since
            ret = (adj_curr - ref_snap.equity_usdt) / ref_snap.equity_usdt
            port_returns.append(ret)

        daily_ret = (
            (sum(port_returns, Decimal("0")) / Decimal(len(port_returns))).quantize(Decimal("0.00000001"))
            if port_returns
            else Decimal("0")
        )
        new_nav = max(Decimal("0.000001"), (prev_nav * (Decimal("1") + daily_ret)).quantize(Decimal("0.000001")))
        new_peak = max(prev_peak, new_nav)
        dd = ((new_peak - new_nav) / new_peak).quantize(Decimal("0.000001")) if new_peak > 0 else Decimal("0")

        CryptoBundleNavDaily.objects.update_or_create(
            bundle=bundle,
            date=today,
            defaults={
                "nav": new_nav,
                "daily_return": daily_ret,
                "peak_nav": new_peak,
                "drawdown": dd,
                "bundle_version": bundle.version,
                "sample_portfolios_count": len(port_returns),
                "composition_snapshot": {
                    "strategy_code": bundle.strategy_code,
                    "sizing_mode": bundle.sizing_mode,
                    "symbols": [s.symbol for s in bundle.symbols.all()],
                },
            },
        )
        updated_count += 1

    return updated_count
