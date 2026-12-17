from decimal import Decimal
from rest_framework import serializers
from apps.crypto_perps.models import (
    CryptoBundle,
    CryptoBundleNavDaily,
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

    def validate_target_annual_vol(self, value):
        if value < Decimal("0.10") or value > Decimal("1.50"):
            raise serializers.ValidationError("target_annual_vol debe estar entre 0.10 (10%) y 1.50 (150%).")
        return value

    def validate_max_gross_leverage(self, value):
        if value < Decimal("0.25") or value > Decimal("3.00"):
            raise serializers.ValidationError("max_gross_leverage debe estar entre 0.25x y 3.00x.")
        return value

    def validate_max_asset_weight(self, value):
        if value < Decimal("0.05") or value > Decimal("1.00"):
            raise serializers.ValidationError("max_asset_weight debe estar entre 0.05 (5%) y 1.00 (100%).")
        return value

    def validate_nominal_leverage(self, value):
        if value < 1 or value > 10:
            raise serializers.ValidationError("nominal_leverage debe estar entre 1x y 10x.")
        return value

    def validate(self, attrs):
        dd1 = attrs.get("dd_scale_1", getattr(self.instance, "dd_scale_1", Decimal("0.15")))
        dd2 = attrs.get("dd_scale_2", getattr(self.instance, "dd_scale_2", Decimal("0.25")))
        if dd1 >= dd2:
            raise serializers.ValidationError({"dd_scale_1": "dd_scale_1 debe ser menor que dd_scale_2."})
        return attrs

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
    planned_weights = serializers.SerializerMethodField()
    stats = serializers.SerializerMethodField()

    class Meta(CryptoPortfolioListSerializer.Meta):
        fields = CryptoPortfolioListSerializer.Meta.fields + [
            "symbols", "recent_trades", "recent_orders", "recent_cycles",
            "recent_cash_flows", "equity_curve", "planned_weights", "stats",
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

    def get_planned_weights(self, obj: CryptoPortfolio):
        """
        Live preview of next-entry weight (%) and notional (USDT) per active symbol
        under the portfolio's current sizing_mode, target_annual_vol & max_gross_leverage.
        """
        from apps.crypto_perps.marketdata import load_candles_dataframe
        from apps.crypto_perps.quant import compute_portfolio_weights

        active_links = list(obj.symbols.filter(status="active").select_related("exchange_symbol"))
        if not active_links:
            return {}
        close_map = {}
        for ps in active_links:
            df = load_candles_dataframe(ps.exchange_symbol, limit=int(obj.vol_lookback_bars) + 5)
            close_map[ps.exchange_symbol.symbol] = df["Close"] if not df.empty else None

        res = compute_portfolio_weights(
            close_series_map=close_map,
            sizing_mode=obj.sizing_mode,
            target_annual_vol=float(obj.target_annual_vol),
            vol_lookback_bars=int(obj.vol_lookback_bars),
            max_asset_weight=float(obj.max_asset_weight),
            max_gross_leverage=float(obj.max_gross_leverage),
            current_equity=float(obj.equity_usdt),
            peak_equity=float(obj.peak_equity_usdt),
            dd_scale_1=float(obj.dd_scale_1),
            dd_scale_2=float(obj.dd_scale_2),
        )
        eq = float(obj.equity_usdt)
        return {
            sym: {
                "weight_pct": round(w * 100.0, 2),
                "notional_usdt": round(eq * w, 2),
                "ann_vol_pct": round(res.volatilities[sym] * 100.0, 1) if res.volatilities.get(sym) else None,
            }
            for sym, w in res.weights.items()
        }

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
        open_links = list(obj.symbols.exclude(position=0).select_related("exchange_symbol"))
        gross_notional = sum(
            (float(ps.qty * (ps.exchange_symbol.last_mark_price or ps.entry_price)) for ps in open_links),
            0.0,
        )
        eq_f = float(obj.equity_usdt)
        current_gross_leverage = round(gross_notional / eq_f, 2) if eq_f > 0 else 0.0

        contributed = float(obj.initial_capital_usdt + obj.net_transfers_usdt)
        base_cap = contributed if contributed > 0 else max(float(obj.initial_capital_usdt), 1.0)
        total_ret_pct = round((float(obj.equity_usdt) / base_cap - 1.0) * 100.0, 2)
        return {
            "total_return_pct": total_ret_pct,
            "net_transfers_usdt": round(float(obj.net_transfers_usdt), 2),
            "gross_notional_usdt": round(gross_notional, 2),
            "current_gross_leverage": current_gross_leverage,
            "total_trades": total_trades,
            "win_rate_pct": round(len(wins) / total_trades * 100.0, 1) if total_trades else 0.0,
            "realized_net_pnl_usdt": round(total_net_pnl, 2),
            "total_fees_usdt": round(total_fees, 2),
            "total_funding_usdt": round(total_funding, 2),
            "avg_slippage_bps": avg_slip_bps,
        }


# ==============================================================================
# Fase 2: Motores Inteligentes Crypto (Admin + Cliente Caja Negra)
# ==============================================================================


class CryptoBundleNavDailySerializer(serializers.ModelSerializer):
    class Meta:
        model = CryptoBundleNavDaily
        fields = ["date", "nav", "daily_return", "drawdown", "bundle_version"]


class AdminCryptoBundleSerializer(serializers.ModelSerializer):
    symbol_ids = serializers.PrimaryKeyRelatedField(
        source="symbols",
        many=True,
        queryset=CryptoExchangeSymbol.objects.all(),
        required=False,
    )
    symbols_detail = CryptoExchangeSymbolSerializer(source="symbols", many=True, read_only=True)
    subscribed_portfolios_count = serializers.SerializerMethodField()
    outdated_portfolios_count = serializers.SerializerMethodField()

    class Meta:
        model = CryptoBundle
        fields = [
            "id", "slug", "name", "short_description", "description",
            "category", "risk_level", "risk_score", "display_order",
            "is_active", "is_published",
            "cagr_1y", "cagr_5y", "max_drawdown", "sharpe_ratio",
            "metrics_as_of", "metrics_source",
            "strategy_code", "strategy_params", "sizing_mode",
            "nominal_leverage", "target_annual_vol", "vol_lookback_bars",
            "max_asset_weight", "max_gross_leverage",
            "dd_scale_1", "dd_scale_2",
            "cold_start_max_age_bars", "cold_start_max_ext_atr",
            "symbol_ids", "symbols_detail",
            "version", "subscribed_portfolios_count", "outdated_portfolios_count",
            "created_at", "updated_at",
        ]
        read_only_fields = ["version", "created_at", "updated_at"]

    def validate_risk_score(self, value):
        if value < 1 or value > 5:
            raise serializers.ValidationError("risk_score debe estar entre 1 y 5.")
        return value

    def validate_nominal_leverage(self, value):
        if value < 1 or value > 10:
            raise serializers.ValidationError("nominal_leverage debe estar entre 1x y 10x.")
        return value

    def validate_target_annual_vol(self, value):
        if value < Decimal("0.10") or value > Decimal("1.50"):
            raise serializers.ValidationError("target_annual_vol debe estar entre 0.10 (10%) y 1.50 (150%).")
        return value

    def validate_max_gross_leverage(self, value):
        if value < Decimal("0.25") or value > Decimal("3.00"):
            raise serializers.ValidationError("max_gross_leverage debe estar entre 0.25x y 3.00x.")
        return value

    def validate_max_asset_weight(self, value):
        if value < Decimal("0.05") or value > Decimal("1.00"):
            raise serializers.ValidationError("max_asset_weight debe estar entre 0.05 (5%) y 1.00 (100%).")
        return value

    def validate(self, attrs):
        dd1 = attrs.get("dd_scale_1", getattr(self.instance, "dd_scale_1", Decimal("0.15")))
        dd2 = attrs.get("dd_scale_2", getattr(self.instance, "dd_scale_2", Decimal("0.25")))
        if dd1 >= dd2:
            raise serializers.ValidationError({"dd_scale_1": "dd_scale_1 debe ser menor que dd_scale_2."})
        return attrs

    def get_subscribed_portfolios_count(self, obj: CryptoBundle) -> int:
        return obj.portfolios.filter(management_mode="managed_bundle").count()

    def get_outdated_portfolios_count(self, obj: CryptoBundle) -> int:
        return obj.portfolios.filter(management_mode="managed_bundle").exclude(synced_bundle_version=obj.version).count()


class ClientCryptoBundleCatalogSerializer(serializers.ModelSerializer):
    """
    Black-box catalog representation of a published CryptoBundle for clients.
    Strictly omits technical parameters (leverage, sizing_mode, vol, dd_scale, cold_start, symbols).
    """
    nav_history = serializers.SerializerMethodField()

    class Meta:
        model = CryptoBundle
        fields = [
            "id", "slug", "name", "short_description", "description",
            "category", "risk_level", "risk_score", "display_order",
            "cagr_1y", "cagr_5y", "max_drawdown", "sharpe_ratio",
            "metrics_as_of", "metrics_source", "nav_history",
        ]

    def get_nav_history(self, obj: CryptoBundle):
        rows = list(obj.nav_history.order_by("-date")[:90])
        rows.reverse()
        return CryptoBundleNavDailySerializer(rows, many=True).data


class ClientCryptoBundleSummarySerializer(serializers.ModelSerializer):
    """Compact black-box bundle card embedded inside a client's CryptoPortfolio."""
    class Meta:
        model = CryptoBundle
        fields = [
            "id", "slug", "name", "short_description",
            "category", "risk_level", "risk_score",
            "cagr_1y", "cagr_5y", "max_drawdown", "sharpe_ratio",
        ]


class ClientCryptoOpenPositionSerializer(serializers.ModelSerializer):
    """Only active open positions (position != 0), with zero internal diagnostics."""
    symbol = serializers.CharField(source="exchange_symbol.symbol", read_only=True)
    side = serializers.SerializerMethodField()
    mark_price = serializers.DecimalField(
        source="exchange_symbol.last_mark_price", max_digits=20, decimal_places=8, read_only=True
    )
    unrealized_pnl_usdt = serializers.SerializerMethodField()
    unrealized_pnl_pct = serializers.SerializerMethodField()
    sl_distance_pct = serializers.SerializerMethodField()

    class Meta:
        model = CryptoPortfolioSymbol
        fields = [
            "id", "symbol", "side", "position", "qty",
            "entry_price", "mark_price", "entry_notional_usdt",
            "entry_time", "sl_price", "sl_distance_pct",
            "accumulated_funding_usdt",
            "unrealized_pnl_usdt", "unrealized_pnl_pct",
        ]

    def get_side(self, obj: CryptoPortfolioSymbol) -> str:
        return "LONG" if obj.position == 1 else "SHORT"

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


class ClientCryptoTradeSerializer(serializers.ModelSerializer):
    symbol = serializers.CharField(source="exchange_symbol.symbol", read_only=True)
    side_label = serializers.SerializerMethodField()

    class Meta:
        model = CryptoTrade
        fields = [
            "id", "symbol", "side", "side_label", "qty",
            "entry_price", "exit_price", "entry_time", "exit_time",
            "fees_usdt", "funding_usdt", "net_pnl_usdt", "return_pct", "exit_reason",
        ]

    def get_side_label(self, obj: CryptoTrade) -> str:
        return "LONG" if obj.side == 1 else "SHORT"


class ClientCryptoPortfolioListSerializer(serializers.ModelSerializer):
    """
    Black-box CryptoPortfolio serializer for clients.
    Strictly hides leverage, sizing_mode, target_annual_vol, dd_scale, cold_start, and flat symbol universe.
    """
    bundle = ClientCryptoBundleSummarySerializer(read_only=True)
    credential_label = serializers.SerializerMethodField()
    current_drawdown_pct = serializers.SerializerMethodField()
    net_pnl_usdt = serializers.SerializerMethodField()
    total_return_pct = serializers.SerializerMethodField()
    open_positions_count = serializers.SerializerMethodField()

    class Meta:
        model = CryptoPortfolio
        fields = [
            "id", "name", "management_mode", "environment",
            "trading_enabled", "bundle",
            "credential", "credential_label",
            "initial_capital_usdt", "net_transfers_usdt",
            "cash_balance_usdt", "equity_usdt", "peak_equity_usdt",
            "net_pnl_usdt", "total_return_pct", "current_drawdown_pct",
            "open_positions_count", "last_synced_at", "created_at",
        ]

    def get_credential_label(self, obj: CryptoPortfolio):
        if not obj.credential:
            return None
        return f"{obj.credential.label} (***{obj.credential.key_fingerprint})"

    def get_current_drawdown_pct(self, obj: CryptoPortfolio) -> float:
        return round(obj.current_drawdown_pct * 100.0, 2)

    def get_net_pnl_usdt(self, obj: CryptoPortfolio) -> float:
        contributed = obj.initial_capital_usdt + obj.net_transfers_usdt
        return round(float(obj.equity_usdt - contributed), 2)

    def get_total_return_pct(self, obj: CryptoPortfolio) -> float:
        contributed = float(obj.initial_capital_usdt + obj.net_transfers_usdt)
        base = contributed if contributed > 0 else max(float(obj.initial_capital_usdt), 1.0)
        return round((float(obj.equity_usdt) / base - 1.0) * 100.0, 2)

    def get_open_positions_count(self, obj: CryptoPortfolio) -> int:
        return obj.symbols.exclude(position=0).count()


class ClientCryptoPortfolioDetailSerializer(ClientCryptoPortfolioListSerializer):
    open_positions = serializers.SerializerMethodField()
    recent_trades = serializers.SerializerMethodField()
    equity_curve = serializers.SerializerMethodField()
    stats = serializers.SerializerMethodField()

    class Meta(ClientCryptoPortfolioListSerializer.Meta):
        fields = ClientCryptoPortfolioListSerializer.Meta.fields + [
            "open_positions", "recent_trades", "equity_curve", "stats",
        ]

    def get_open_positions(self, obj: CryptoPortfolio):
        qs = obj.symbols.exclude(position=0).select_related("exchange_symbol").order_by("exchange_symbol__symbol")
        return ClientCryptoOpenPositionSerializer(qs, many=True).data

    def get_recent_trades(self, obj: CryptoPortfolio):
        qs = obj.trades.select_related("exchange_symbol")[:40]
        return ClientCryptoTradeSerializer(qs, many=True).data

    def get_equity_curve(self, obj: CryptoPortfolio):
        snaps = list(obj.equity_snapshots.order_by("-timestamp")[:200])
        snaps.reverse()
        return CryptoEquitySnapshotSerializer(snaps, many=True).data

    def get_stats(self, obj: CryptoPortfolio):
        trades = list(obj.trades.all())
        total_trades = len(trades)
        wins = [t for t in trades if t.net_pnl_usdt > 0]
        realized_net_pnl = sum((float(t.net_pnl_usdt) for t in trades), 0.0)
        open_links = list(obj.symbols.exclude(position=0).select_related("exchange_symbol"))
        unrealized_pnl = sum(
            (
                float(
                    Decimal(ps.position)
                    * ps.qty
                    * ((ps.exchange_symbol.last_mark_price or ps.entry_price) - ps.entry_price)
                )
                for ps in open_links
                if ps.qty > 0 and ps.entry_price > 0
            ),
            0.0,
        )
        return {
            "total_return_pct": self.get_total_return_pct(obj),
            "net_pnl_usdt": self.get_net_pnl_usdt(obj),
            "realized_net_pnl_usdt": round(realized_net_pnl, 2),
            "unrealized_pnl_usdt": round(unrealized_pnl, 2),
            "total_trades": total_trades,
            "win_rate_pct": round(len(wins) / total_trades * 100.0, 1) if total_trades else 0.0,
        }

