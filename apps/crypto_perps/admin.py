from django.contrib import admin
from .models import (
    CryptoExchangeSymbol,
    CryptoCandle,
    CryptoCredential,
    CryptoBundle,
    CryptoBundleNavDaily,
    CryptoPortfolio,
    CryptoPortfolioSymbol,
    CryptoCycleRun,
    CryptoOrder,
    CryptoTrade,
    CryptoEquitySnapshot,
    CryptoCashFlow,
)


@admin.register(CryptoExchangeSymbol)
class CryptoExchangeSymbolAdmin(admin.ModelAdmin):
    list_display = ("symbol", "tier", "is_recommended", "contract_status", "last_mark_price", "vol_24h_usd", "warmup_bars")
    list_filter = ("tier", "is_recommended", "contract_status")
    search_fields = ("symbol",)


@admin.register(CryptoCredential)
class CryptoCredentialAdmin(admin.ModelAdmin):
    list_display = ("user", "label", "environment", "key_fingerprint", "created_at")
    list_filter = ("environment",)


@admin.register(CryptoBundle)
class CryptoBundleAdmin(admin.ModelAdmin):
    list_display = ("name", "slug", "risk_level", "sizing_mode", "nominal_leverage", "is_active", "is_published", "version")
    list_filter = ("is_active", "is_published", "risk_level", "sizing_mode")
    search_fields = ("name", "slug")
    filter_horizontal = ("symbols",)


@admin.register(CryptoBundleNavDaily)
class CryptoBundleNavDailyAdmin(admin.ModelAdmin):
    list_display = ("bundle", "date", "nav", "daily_return", "drawdown", "bundle_version", "sample_portfolios_count")
    list_filter = ("bundle",)


@admin.register(CryptoPortfolio)
class CryptoPortfolioAdmin(admin.ModelAdmin):
    list_display = ("name", "user", "management_mode", "bundle", "environment", "sizing_mode", "trading_enabled", "equity_usdt", "peak_equity_usdt")
    list_filter = ("management_mode", "environment", "sizing_mode", "trading_enabled")


@admin.register(CryptoPortfolioSymbol)
class CryptoPortfolioSymbolAdmin(admin.ModelAdmin):
    list_display = ("portfolio", "exchange_symbol", "status", "position", "qty", "entry_price", "sl_price", "blocked_long_until_reset", "blocked_short_until_reset")
    list_filter = ("portfolio", "status", "position")


@admin.register(CryptoCycleRun)
class CryptoCycleRunAdmin(admin.ModelAdmin):
    list_display = ("portfolio", "bar_open_time", "status", "equity_usdt", "dd_scale", "duration_seconds")
    list_filter = ("portfolio", "status")


@admin.register(CryptoOrder)
class CryptoOrderAdmin(admin.ModelAdmin):
    list_display = ("portfolio", "exchange_symbol", "purpose", "order_type", "side", "qty", "fill_price", "slippage_bps", "status", "created_at")
    list_filter = ("portfolio", "purpose", "status")


@admin.register(CryptoTrade)
class CryptoTradeAdmin(admin.ModelAdmin):
    list_display = ("portfolio", "exchange_symbol", "side", "entry_price", "exit_price", "net_pnl_usdt", "return_pct", "exit_reason", "exit_time")
    list_filter = ("portfolio", "exit_reason")


@admin.register(CryptoEquitySnapshot)
class CryptoEquitySnapshotAdmin(admin.ModelAdmin):
    list_display = ("portfolio", "timestamp", "equity_usdt", "unrealized_pnl_usdt", "gross_notional_usdt", "drawdown_pct", "open_positions_count")
    list_filter = ("portfolio", "source")


@admin.register(CryptoCandle)
class CryptoCandleAdmin(admin.ModelAdmin):
    list_display = ("symbol", "open_time", "close", "funding_rate", "is_closed")
    list_filter = ("symbol", "is_closed")


@admin.register(CryptoCashFlow)
class CryptoCashFlowAdmin(admin.ModelAdmin):
    list_display = ("portfolio", "flow_type", "symbol", "amount_usdt", "asset", "occurred_at", "tran_id")
    list_filter = ("portfolio", "flow_type", "asset")
