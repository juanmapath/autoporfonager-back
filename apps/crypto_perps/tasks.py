"""
Isolated Celery tasks for Crypto 24/7 Perpetual Futures running exclusively on the
dedicated `crypto_247` queue so they never compete with Stocks (`main` / `execution`).
"""
import logging
from celery import shared_task
from django.conf import settings

logger = logging.getLogger(__name__)


@shared_task(name="crypto_run_8h_preclose_cycle", queue="crypto_247")
def crypto_run_8h_preclose_cycle(force: bool = False):
    """
    Runs at 07:57, 15:57, and 23:57 UTC (3 minutes before each 8h Binance Futures close).
    1) Performs a SINGLE shared 8h kline download across all tracked symbols (including forming bar).
    2) Executes TF_210_ATRSL pre-close cycle independently for each CryptoPortfolio.
    """
    if not getattr(settings, "CRYPTO_ENGINE_ENABLED", False) and not force:
        logger.info("CRYPTO_ENGINE_ENABLED=False -> skipping crypto_run_8h_preclose_cycle.")
        return {"skipped": True, "reason": "disabled"}

    from apps.crypto_perps.marketdata import sync_all_active_symbols_8h, refresh_all_mark_prices
    from apps.crypto_perps.models import CryptoPortfolio
    from apps.crypto_perps.engine import run_8h_preclose_cycle_for_portfolio
    from apps.crypto_perps.bundles import record_crypto_bundle_nav_daily

    sync_counts = sync_all_active_symbols_8h(include_forming=True)
    refresh_all_mark_prices()

    results = {}
    for portfolio in CryptoPortfolio.objects.all():
        try:
            run = run_8h_preclose_cycle_for_portfolio(portfolio, force=force)
            results[portfolio.id] = {
                "name": portfolio.name,
                "status": run.status,
                "equity_usdt": float(run.equity_usdt),
                "actions": run.actions_summary,
            }
        except Exception as e:
            logger.exception(f"Unhandled error in crypto cycle for portfolio {portfolio.id}: {e}")
            results[portfolio.id] = {"name": portfolio.name, "status": "failed", "error": str(e)}

    try:
        record_crypto_bundle_nav_daily()
    except Exception as e:
        logger.warning(f"CryptoBundleNavDaily update failed: {e}")

    return {"synced_symbols": len(sync_counts), "portfolios": results}


@shared_task(name="crypto_run_watchdog", queue="crypto_247")
def crypto_run_watchdog():
    """
    Lightweight 10-minute 24/7 watchdog on queue `crypto_247`:
      1) Consolidates any recently closed 8h candles (after 00:00, 08:00, 16:00 UTC) + funding rates.
      2) Refreshes live mark prices in 1 single REST call.
      3) Reconciles every active CryptoPortfolio: syncs real Binance transfers & funding,
         detects intrabar SLs with exact avgPrice/commission, repairs naked positions, and updates MTM equity.
    """
    if not getattr(settings, "CRYPTO_ENGINE_ENABLED", False):
        return {"skipped": True, "reason": "disabled"}

    from django.db.models import Q
    from apps.crypto_perps.marketdata import consolidate_closed_candles_and_funding, refresh_all_mark_prices
    from apps.crypto_perps.models import CryptoPortfolio
    from apps.crypto_perps.engine import reconcile_portfolio_state

    consolidated = consolidate_closed_candles_and_funding()
    prices = refresh_all_mark_prices()

    results = {}
    watched_qs = CryptoPortfolio.objects.filter(
        Q(trading_enabled=True) | Q(symbols__position__in=[1, -1])
    ).distinct()
    for portfolio in watched_qs:
        try:
            results[portfolio.id] = reconcile_portfolio_state(portfolio, repair_missing_sl=True)
        except Exception as e:
            logger.error(f"Watchdog error for crypto portfolio {portfolio.id} ({portfolio.name}): {e}")
            results[portfolio.id] = {"error": str(e)}

    return {
        "consolidated_symbols": consolidated,
        "mark_prices_updated": len(prices),
        "portfolios": results,
    }
