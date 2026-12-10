"""
Shared global Binance USD-M Futures market data layer (8h candles, funding rates,
mark prices, and /fapi/v1/exchangeInfo symbol validation).
All CryptoPortfolios share the same CryptoExchangeSymbol & CryptoCandle tables.
"""
import logging
from datetime import datetime, timezone as dt_timezone
from decimal import Decimal
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from django.db import transaction
from django.utils import timezone

from apps.crypto_perps.binance_client import BinanceFuturesClient
from apps.crypto_perps.models import CryptoCandle, CryptoExchangeSymbol
from apps.crypto_perps.quant import RECOMMENDED_UNIVERSE

logger = logging.getLogger(__name__)

WARMUP_CANDLES_TARGET = 450
BAR_MS_8H = 8 * 3600 * 1000


def _ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=dt_timezone.utc)


def current_8h_bar_open_time(now: Optional[datetime] = None) -> datetime:
    """Returns the UTC open_time of the currently active 8h candle (00:00, 08:00, or 16:00 UTC)."""
    now = (now or timezone.now()).astimezone(dt_timezone.utc)
    bar_hour = (now.hour // 8) * 8
    return now.replace(hour=bar_hour, minute=0, second=0, microsecond=0)


def _extract_symbol_filters(sym_info: dict) -> dict:
    filters = {f["filterType"]: f for f in sym_info.get("filters", [])}
    price_f = filters.get("PRICE_FILTER", {})
    lot_f = filters.get("LOT_SIZE", {})
    notional_f = filters.get("MIN_NOTIONAL", {})

    return {
        "contract_status": sym_info.get("status", "TRADING"),
        "tick_size": Decimal(str(price_f.get("tickSize", "0.01"))),
        "step_size": Decimal(str(lot_f.get("stepSize", "0.001"))),
        "min_qty": Decimal(str(lot_f.get("minQty", "0.001"))),
        "min_notional": Decimal(str(notional_f.get("notional", "5.0"))),
        "price_precision": int(sym_info.get("pricePrecision", 2)),
        "qty_precision": int(sym_info.get("quantityPrecision", 3)),
        "onboard_date": _ms_to_dt(sym_info["onboardDate"]) if sym_info.get("onboardDate") else None,
    }


def validate_and_sync_symbol(
    symbol: str,
    tier: str = "Custom",
    is_recommended: bool = False,
    client: Optional[BinanceFuturesClient] = None,
    exchange_info: Optional[dict] = None,
    tickers_map: Optional[Dict[str, dict]] = None,
    sync_warmup: bool = True,
) -> Tuple[CryptoExchangeSymbol, dict]:
    """
    Validates that `symbol` is an active Binance USD-M USDT PERPETUAL contract,
    upserts its exchange filters + liquidity metrics, and optionally downloads
    450 8h warmup candles + 30d funding stats.
    Returns (CryptoExchangeSymbol, quality_warnings_dict).
    """
    sym = symbol.strip().upper()
    client = client or BinanceFuturesClient(environment="live")
    exchange_info = exchange_info or client.get_exchange_info()

    sym_info = next((s for s in exchange_info.get("symbols", []) if s.get("symbol") == sym), None)
    if sym_info is None:
        raise ValueError(f"El símbolo '{sym}' no existe en Binance USD-M Futures (fapi).")
    if sym_info.get("contractType") != "PERPETUAL" or sym_info.get("quoteAsset") != "USDT":
        raise ValueError(f"'{sym}' no es un contrato PERPETUAL liquidado en USDT.")
    if sym_info.get("status") != "TRADING":
        raise ValueError(f"'{sym}' no está en estado TRADING (actual: {sym_info.get('status')}).")

    parsed = _extract_symbol_filters(sym_info)

    # 24h quote volume
    vol_24h = Decimal("0")
    if tickers_map is None:
        try:
            tickers = client.get_24h_tickers()
            tickers_map = {t["symbol"]: t for t in tickers}
        except Exception as e:
            logger.warning(f"Could not fetch 24h tickers: {e}")
            tickers_map = {}
    t_info = tickers_map.get(sym)
    if t_info:
        vol_24h = Decimal(str(t_info.get("quoteVolume", "0")))

    # 30-day average 8h funding rate (90 events)
    avg_funding = Decimal("0")
    try:
        f_rows = client.get_funding_rates(sym, limit=90)
        if f_rows:
            avg_funding = sum((Decimal(str(r["fundingRate"])) for r in f_rows), Decimal("0")) / Decimal(len(f_rows))
    except Exception as e:
        logger.warning(f"Could not fetch funding stats for {sym}: {e}")

    # Current mark price
    mark_px = Decimal("0")
    try:
        m = client.get_mark_prices(sym)
        if isinstance(m, dict) and m.get("markPrice"):
            mark_px = Decimal(str(m["markPrice"]))
    except Exception:
        pass

    obj, _ = CryptoExchangeSymbol.objects.update_or_create(
        symbol=sym,
        defaults={
            **parsed,
            "tier": tier,
            "is_recommended": is_recommended,
            "vol_24h_usd": vol_24h,
            "avg_funding_30d": avg_funding,
            "last_mark_price": mark_px,
            "last_mark_updated_at": timezone.now() if mark_px > 0 else None,
            "last_synced_at": timezone.now(),
        },
    )

    if sync_warmup:
        sync_candles_for_symbol(obj, limit=WARMUP_CANDLES_TARGET, include_forming=True, client=client)

    # Evaluate Section 6 quality filters (non-blocking warnings for operator visibility)
    warnings = []
    if vol_24h < Decimal("100000000"):
        warnings.append(f"Volumen 24h (${vol_24h:,.0f}) < $100M recomendados")
    if obj.onboard_date:
        age_days = (timezone.now() - obj.onboard_date).days
        if age_days < 180:
            warnings.append(f"Antigüedad en futuros ({age_days} días) < 180 días recomendados")
    if abs(avg_funding) > Decimal("0.0005"):
        warnings.append(f"Funding promedio 30d ({avg_funding * 100:.4f}%/8h) supera 0.05%/8h")
    if obj.warmup_bars < 350:
        warnings.append(f"Solo {obj.warmup_bars} velas 8h disponibles (< 350 requeridas para DEMA 210)")

    return obj, {"warnings": warnings, "warmup_bars": obj.warmup_bars}


def seed_recommended_universe(sync_warmup: bool = True) -> List[CryptoExchangeSymbol]:
    """Seeds/refreshes all 12 recommended pairs from Section 6 of the Production Spec."""
    client = BinanceFuturesClient(environment="live")
    exchange_info = client.get_exchange_info()
    tickers_map = {t["symbol"]: t for t in client.get_24h_tickers()}

    seeded = []
    for sym, tier in RECOMMENDED_UNIVERSE:
        try:
            obj, _ = validate_and_sync_symbol(
                sym,
                tier=tier,
                is_recommended=True,
                client=client,
                exchange_info=exchange_info,
                tickers_map=tickers_map,
                sync_warmup=sync_warmup,
            )
            seeded.append(obj)
        except Exception as e:
            logger.error(f"Failed seeding recommended symbol {sym}: {e}")
    return seeded


def sync_candles_for_symbol(
    ex_sym: CryptoExchangeSymbol,
    limit: int = WARMUP_CANDLES_TARGET,
    include_forming: bool = True,
    client: Optional[BinanceFuturesClient] = None,
) -> int:
    """
    Fetches 8h klines from Binance fapi and upserts into CryptoCandle.
    When include_forming=True (used at HH:57 UTC pre-close), the currently open candle
    is stored with is_closed=False so TF_210_ATRSL evaluates the live 99.6%-complete bar.
    """
    client = client or BinanceFuturesClient(environment="live")
    raw_klines = client.get_klines(ex_sym.symbol, interval="8h", limit=min(limit, 1500))
    if not raw_klines:
        return 0

    now_ms = int(timezone.now().timestamp() * 1000)
    to_upsert = []
    for k in raw_klines:
        open_ms = int(k[0])
        close_ms = int(k[6])
        is_closed = close_ms <= now_ms
        if not is_closed and not include_forming:
            continue
        to_upsert.append(
            CryptoCandle(
                symbol=ex_sym,
                open_time=_ms_to_dt(open_ms),
                close_time=_ms_to_dt(close_ms),
                open=Decimal(str(k[1])),
                high=Decimal(str(k[2])),
                low=Decimal(str(k[3])),
                close=Decimal(str(k[4])),
                volume=Decimal(str(k[5])),
                is_closed=is_closed,
            )
        )

    if not to_upsert:
        return 0

    with transaction.atomic():
        CryptoCandle.objects.bulk_create(
            to_upsert,
            update_conflicts=True,
            unique_fields=["symbol", "open_time"],
            update_fields=["close_time", "open", "high", "low", "close", "volume", "is_closed", "updated_at"],
        )

    closed_count = CryptoCandle.objects.filter(symbol=ex_sym, is_closed=True).count()
    ex_sym.warmup_bars = closed_count
    ex_sym.last_mark_price = to_upsert[-1].close
    ex_sym.last_mark_updated_at = timezone.now()
    ex_sym.last_synced_at = timezone.now()
    ex_sym.save(update_fields=["warmup_bars", "last_mark_price", "last_mark_updated_at", "last_synced_at", "updated_at"])
    return len(to_upsert)


def sync_all_active_symbols_8h(include_forming: bool = True) -> Dict[str, int]:
    """
    Single shared market data download across ALL active/closing_only CryptoPortfolioSymbols.
    Downloads 5 recent candles if symbol already has warmup (>= 380 bars), else 450 bars.
    """
    client = BinanceFuturesClient(environment="live")
    sym_ids = (
        CryptoExchangeSymbol.objects.filter(portfolio_links__status__in=["active", "closing_only"])
        .distinct()
    )
    counts: Dict[str, int] = {}
    for ex_sym in sym_ids:
        limit = 6 if ex_sym.warmup_bars >= 380 else WARMUP_CANDLES_TARGET
        try:
            counts[ex_sym.symbol] = sync_candles_for_symbol(
                ex_sym, limit=limit, include_forming=include_forming, client=client
            )
        except Exception as e:
            logger.error(f"Error syncing 8h candles for {ex_sym.symbol}: {e}")
            counts[ex_sym.symbol] = -1
    return counts


def consolidate_closed_candles_and_funding() -> int:
    """
    Called by the 2-minute watchdog: whenever any CryptoCandle has is_closed=False
    and its close_time has passed (after 00:00, 08:00, 16:00 UTC), fetches the final
    official OHLCV + Binance funding rate and marks is_closed=True so DEMA(210) never drifts.
    """
    now = timezone.now()
    stale_sym_ids = list(
        CryptoCandle.objects.filter(is_closed=False, close_time__lte=now)
        .values_list("symbol_id", flat=True)
        .distinct()
    )
    if not stale_sym_ids:
        return 0

    client = BinanceFuturesClient(environment="live")
    updated_syms = 0
    for ex_sym in CryptoExchangeSymbol.objects.filter(id__in=stale_sym_ids):
        try:
            sync_candles_for_symbol(ex_sym, limit=6, include_forming=False, client=client)
            # Attach latest funding rates to recently closed candles
            f_rows = client.get_funding_rates(ex_sym.symbol, limit=10)
            for fr in f_rows:
                f_dt = _ms_to_dt(int(fr["fundingTime"]))
                rate = Decimal(str(fr["fundingRate"]))
                # Funding at 08:00:00 belongs to the 00:00..08:00 closed candle (close_time 07:59:59.999)
                bar_open = f_dt - pd.Timedelta(hours=8)
                CryptoCandle.objects.filter(
                    symbol=ex_sym,
                    open_time=bar_open.replace(minute=0, second=0, microsecond=0),
                ).update(funding_rate=rate)
            updated_syms += 1
        except Exception as e:
            logger.warning(f"Failed consolidating closed candle for {ex_sym.symbol}: {e}")
    return updated_syms


def refresh_all_mark_prices(symbols: Optional[Iterable[str]] = None) -> Dict[str, Decimal]:
    """Single REST call to /fapi/v1/premiumIndex updating mark prices for all tracked symbols."""
    client = BinanceFuturesClient(environment="live")
    data = client.get_mark_prices()
    if not isinstance(data, list):
        return {}
    wanted = set(symbols) if symbols is not None else set(
        CryptoExchangeSymbol.objects.values_list("symbol", flat=True)
    )
    now = timezone.now()
    prices: Dict[str, Decimal] = {}
    for item in data:
        sym = item.get("symbol")
        if sym in wanted and item.get("markPrice"):
            px = Decimal(str(item["markPrice"]))
            prices[sym] = px
            CryptoExchangeSymbol.objects.filter(symbol=sym).update(
                last_mark_price=px, last_mark_updated_at=now
            )
    return prices


def load_candles_dataframe(ex_sym: CryptoExchangeSymbol, limit: int = 500) -> pd.DataFrame:
    """Loads the latest `limit` 8h candles for `ex_sym` ascending by open_time as a DataFrame."""
    qs = (
        CryptoCandle.objects.filter(symbol=ex_sym)
        .order_by("-open_time")[:limit]
        .values("open_time", "close_time", "open", "high", "low", "close", "volume", "funding_rate", "is_closed")
    )
    rows = list(qs)
    if not rows:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume", "fundingRate", "is_closed"])
    rows.reverse()
    df = pd.DataFrame(rows)
    df = df.rename(
        columns={
            "open_time": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
            "funding_rate": "fundingRate",
        }
    )
    for c in ("Open", "High", "Low", "Close", "Volume", "fundingRate"):
        df[c] = df[c].astype(float)
    return df
