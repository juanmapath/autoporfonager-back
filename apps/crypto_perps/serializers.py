from decimal import Decimal
from rest_framework import serializers
from apps.crypto_perps.models import (
    CryptoCashFlow,
    CryptoCredential,
    CryptoCycleRun,
    CryptoEquitySnapshot,
    CryptoExchangeSymbol,
    CryptoOrder,
    CryptoPortfolio,
    CryptoPortfolioSymbol,
    CryptoTrade,
)


class CryptoExchangeSymbolSerializer(serializers.ModelSerializer):
    class Meta:
        model = CryptoExchangeSymbol
        fields = [
            "id", "symbol", "tier", "is_recommended", "contract_status",
            "tick_size", "step_size", "min_qty", "min_notional",
            "price_precision", "qty_precision", "onboard_date",
            "vol_24h_usd", "avg_funding_30d", "last_mark_price",
            "last_mark_updated_at", "warmup_bars", "last_synced_at",
        ]


class CryptoCredentialSerializer(serializers.ModelSerializer):
    is_archived = serializers.BooleanField(read_only=True)

    class Meta:
        model = CryptoCredential
        fields = ["id", "label", "environment", "key_fingerprint", "is_archived", "created_at"]


class CryptoPortfolioSymbolSerializer(serializers.ModelSerializer):
    symbol = serializers.CharField(source="exchange_symbol.symbol", read_only=True)
    tier = serializers.CharField(source="exchange_symbol.tier", read_only=True)
    mark_price = serializers.DecimalField(
        source="exchange_symbol.last_mark_price", max_digits=20, decimal_places=8, read_only=True
    )
    min_notional = serializers.DecimalField(
        source="exchange_symbol.min_notional", max_digits=14, decimal_places=4, read_only=True
    )
    warmup_bars = serializers.IntegerField(source="exchange_symbol.warmup_bars", read_only=True)
    unrealized_pnl_usdt = serializers.SerializerMethodField()
    unrealized_pnl_pct = serializers.SerializerMethodField()
    sl_distance_pct = serializers.SerializerMethodField()

    class Meta:
        model = CryptoPortfolioSymbol
        fields = [
            "id", "exchange_symbol", "symbol", "tier", "status",
            "position", "qty", "entry_price", "entry_atr", "entry_notional_usdt",
            "entry_time", "sl_price", "sl_order_id",
            "blocked_long_until_reset", "blocked_short_until_reset", "cold_start_checked",
            "accumulated_funding_usdt", "mark_price", "min_notional", "warmup_bars",
            "unrealized_pnl_usdt", "unrealized_pnl_pct", "sl_distance_pct",
            "last_diagnostics", "updated_at",
        ]

    def get_unrealized_pnl_usdt(self, obj: CryptoPortfolioSymbol) -> float:
        if obj.position == 0 or obj.qty <= 0 or obj.entry_price <= 0:
            return 0.0
        mark = obj.exchange_symbol.last_mark_price or obj.entry_price
        return round(float(Decimal(obj.position) * obj.qty * (mark - obj.entry_price)), 4)

    def get_unrealized_pnl_pct(self, obj: CryptoPortfolioSymbol) -> float:
        if obj.position == 0 or obj.entry_price <= 0:
            return 0.0
        mark = obj.exchange_symbol.last_mark_price or obj.entry_price
        return round(float(Decimal(obj.position) * (mark - obj.entry_price) / obj.entry_price * Decimal("100")), 2)

    def get_sl_distance_pct(self, obj: CryptoPortfolioSymbol):
        if obj.position == 0 or obj.sl_price <= 0:
            return None
        mark = obj.exchange_symbol.last_mark_price or obj.entry_price
        if mark <= 0:
            return None
        dist = Decimal(obj.position) * (mark - obj.sl_price) / mark * Decimal("100")
        return round(float(dist), 2)


class CryptoOrderSerializer(serializers.ModelSerializer):
    symbol = serializers.CharField(source="exchange_symbol.symbol", read_only=True)

    class Meta:
        model = CryptoOrder
        fields = [
            "id", "symbol", "client_order_id", "exchange_order_id",
            "purpose", "order_type", "side", "reduce_only", "qty",
            "stop_price", "decision_price", "fill_price", "fee_usdt",
            "slippage_bps", "status", "created_at",
        ]


class CryptoTradeSerializer(serializers.ModelSerializer):
    symbol = serializers.CharField(source="exchange_symbol.symbol", read_only=True)

    class Meta:
        model = CryptoTrade
        fields = [
            "id", "symbol", "side", "qty", "entry_price", "exit_price",
            "entry_time", "exit_time", "gross_pnl_usdt", "fees_usdt",
            "funding_usdt", "net_pnl_usdt", "return_pct", "exit_reason",
        ]


class CryptoCycleRunSerializer(serializers.ModelSerializer):
    class Meta:
        model = CryptoCycleRun
        fields = [
            "id", "bar_open_time", "status", "equity_usdt", "dd_scale",
            "actions_summary", "errors", "duration_seconds", "created_at",
        ]


class CryptoEquitySnapshotSerializer(serializers.ModelSerializer):
    class Meta:
        model = CryptoEquitySnapshot
        fields = [
            "timestamp", "equity_usdt", "cash_balance_usdt",
            "unrealized_pnl_usdt", "gross_notional_usdt",
            "drawdown_pct", "open_positions_count", "source",
        ]


class CryptoCashFlowSerializer(serializers.ModelSerializer):
    class Meta:
        model = CryptoCashFlow
        fields = ["id", "flow_type", "symbol", "amount_usdt", "asset", "tran_id", "occurred_at"]


class CryptoPortfolioListSerializer(serializers.ModelSerializer):
    current_drawdown_pct = serializers.SerializerMethodField()
    open_positions_count = serializers.SerializerMethodField()
    active_symbols_count = serializers.SerializerMethodField()
    credential_label = serializers.SerializerMethodField()

    class Meta:
        model = CryptoPortfolio
        fields = [
            "id", "name", "environment", "credential", "credential_label",
            "trading_enabled", "sizing_mode",
            "initial_capital_usdt", "net_transfers_usdt", "cash_balance_usdt", "equity_usdt", "peak_equity_usdt",
            "current_drawdown_pct", "nominal_leverage",
            "target_annual_vol", "vol_lookback_bars", "max_asset_weight", "max_gross_leverage",
            "dd_scale_1", "dd_scale_2", "cold_start_max_age_bars", "cold_start_max_ext_atr",
            "telegram_enabled", "telegram_chat_id",
            "open_positions_count", "active_symbols_count",
            "last_health", "last_synced_at", "created_at",
        ]
        read_only_fields = ["net_transfers_usdt", "cash_balance_usdt", "equity_usdt", "peak_equity_usdt", "last_health", "last_synced_at"]

    def get_current_drawdown_pct(self, obj: CryptoPortfolio) -> float:
        return round(obj.current_drawdown_pct * 100.0, 2)

    def get_open_positions_count(self, obj: CryptoPortfolio) -> int:
        return obj.symbols.exclude(position=0).count()

    def get_active_symbols_count(self, obj: CryptoPortfolio) -> int:
        return obj.symbols.filter(status="active").count()

    def get_credential_label(self, obj: CryptoPortfolio):
        if not obj.credential:
            return None
        return f"{obj.credential.label} (***{obj.credential.key_fingerprint})"


class CryptoPortfolioDetailSerializer(CryptoPortfolioListSerializer):
    symbols = CryptoPortfolioSymbolSerializer(many=True, read_only=True)
    recent_trades = serializers.SerializerMethodField()
    recent_orders = serializers.SerializerMethodField()
    recent_cycles = serializers.SerializerMethodField()
    recent_cash_flows = serializers.SerializerMethodField()
    equity_curve = serializers.SerializerMethodField()
    stats = serializers.SerializerMethodField()

    class Meta(CryptoPortfolioListSerializer.Meta):
        fields = CryptoPortfolioListSerializer.Meta.fields + [
            "symbols", "recent_trades", "recent_orders", "recent_cycles", "recent_cash_flows", "equity_curve", "stats",
        ]

    def get_recent_trades(self, obj: CryptoPortfolio):
        return CryptoTradeSerializer(obj.trades.select_related("exchange_symbol")[:40], many=True).data

    def get_recent_orders(self, obj: CryptoPortfolio):
        return CryptoOrderSerializer(obj.orders.select_related("exchange_symbol")[:40], many=True).data

    def get_recent_cycles(self, obj: CryptoPortfolio):
        return CryptoCycleRunSerializer(obj.cycle_runs.all()[:20], many=True).data

    def get_recent_cash_flows(self, obj: CryptoPortfolio):
        return CryptoCashFlowSerializer(obj.cash_flows.all()[:50], many=True).data

    def get_equity_curve(self, obj: CryptoPortfolio):
        snaps = list(obj.equity_snapshots.order_by("-timestamp")[:200])
        snaps.reverse()
        return CryptoEquitySnapshotSerializer(snaps, many=True).data

    def get_stats(self, obj: CryptoPortfolio):
        trades = list(obj.trades.all())
        total_trades = len(trades)
        wins = [t for t in trades if t.net_pnl_usdt > 0]
        total_net_pnl = sum((float(t.net_pnl_usdt) for t in trades), 0.0)
        total_fees = sum((float(t.fees_usdt) for t in trades), 0.0)
        total_funding = sum((float(t.funding_usdt) for t in trades), 0.0)
        orders_with_slip = list(
            obj.orders.exclude(slippage_bps=None).values_list("slippage_bps", flat=True)[:100]
        )
        avg_slip_bps = (
            round(sum(float(x) for x in orders_with_slip) / len(orders_with_slip), 2)
            if orders_with_slip
            else 0.0
        )
        contributed = float(obj.initial_capital_usdt + obj.net_transfers_usdt)
        base_cap = contributed if contributed > 0 else max(float(obj.initial_capital_usdt), 1.0)
        total_ret_pct = round((float(obj.equity_usdt) / base_cap - 1.0) * 100.0, 2)
        return {
            "total_return_pct": total_ret_pct,
            "net_transfers_usdt": round(float(obj.net_transfers_usdt), 2),
            "total_trades": total_trades,
            "win_rate_pct": round(len(wins) / total_trades * 100.0, 1) if total_trades else 0.0,
            "realized_net_pnl_usdt": round(total_net_pnl, 2),
            "total_fees_usdt": round(total_fees, 2),
            "total_funding_usdt": round(total_funding, 2),
            "avg_slippage_bps": avg_slip_bps,
        }
