from rest_framework import serializers
from decimal import Decimal
from apps.portfolios.models import (
    Allocation,
    AllocationChange,
    ClientPlatformConfig,
    Portfolio,
    PortfolioBundleAllocation,
    RecommendedAllocation,
    RecommendedPortfolio,
)
from apps.brokers.serializers import BrokerAccountSerializer
from apps.strategies.serializers import StrategySerializer


class AllocationSerializer(serializers.ModelSerializer):
    strategy_name = serializers.CharField(source="strategy.name", read_only=True)
    strategy_slug = serializers.CharField(source="strategy.slug", read_only=True)
    strategy_detail = StrategySerializer(source="strategy", read_only=True)
    sleeve_value = serializers.SerializerMethodField()
    weight_actual = serializers.SerializerMethodField()
    weight_deviation = serializers.SerializerMethodField()

    class Meta:
        model = Allocation
        fields = [
            "id", "portfolio", "strategy", "strategy_name", "strategy_slug", "strategy_detail",
            "target_weight", "broker_account", "enabled",
            "sleeve_value", "weight_actual", "weight_deviation",
        ]
        read_only_fields = ["id"]

    def _sleeve(self, obj):
        """Valor de manga y peso real (None si el portafolio aun no tiene contabilidad por manga)."""
        cache = self.__dict__.setdefault("_sleeve_cache", {})
        pid = obj.portfolio_id
        if pid not in cache:
            from apps.accounting.sleeves import has_sleeve_accounts, sleeve_values
            from apps.accounting.services import portfolio_equity
            portfolio = obj.portfolio
            if not has_sleeve_accounts(portfolio):
                cache[pid] = None
            else:
                cache[pid] = (sleeve_values(portfolio), portfolio_equity(portfolio, refresh=False)["equity"])
        data = cache[pid]
        if data is None:
            return None
        values, equity = data
        value = values.get(obj.strategy_id, {}).get("value", Decimal("0"))
        return value, (value / equity if equity > 0 else Decimal("0"))

    def get_sleeve_value(self, obj):
        sleeve = self._sleeve(obj)
        return None if sleeve is None else float(round(sleeve[0], 2))

    def get_weight_actual(self, obj):
        sleeve = self._sleeve(obj)
        return None if sleeve is None else float(round(sleeve[1], 4))

    def get_weight_deviation(self, obj):
        """Desviacion en puntos de peso (actual - objetivo)."""
        sleeve = self._sleeve(obj)
        return None if sleeve is None else float(round(sleeve[1] - obj.target_weight, 4))


class AllocationChangeSerializer(serializers.ModelSerializer):
    strategy_name = serializers.CharField(source="strategy.name", read_only=True)
    strategy_slug = serializers.CharField(source="strategy.slug", read_only=True)

    class Meta:
        model = AllocationChange
        fields = [
            "id", "strategy", "strategy_name", "strategy_slug", "old_weight", "new_weight",
            "source", "apply_mode", "status", "applied", "effective_at", "resolved_at", "created_at",
        ]
        read_only_fields = fields


def pending_changes_payload(portfolio) -> dict:
    """Cambios de peso pendientes y cuándo se aplicarían (fecha NY estimada y motivo)."""
    from apps.portfolios.allocation_changes import estimated_apply_date, pending_changes
    changes = list(pending_changes(portfolio))
    apply_date, trigger = estimated_apply_date(portfolio) if changes else (None, None)
    return {
        "pending_changes": AllocationChangeSerializer(changes, many=True).data,
        "estimated_apply_date": apply_date.isoformat() if apply_date else None,
        "apply_trigger": trigger,
    }


class ClientBundleSerializer(serializers.ModelSerializer):
    """
    Ficha comercial caja negra de un Motor Inteligente para clientes.
    Nunca expone bots internos, pesos internos ni parámetros de estrategias.
    """
    class Meta:
        model = RecommendedPortfolio
        fields = [
            "id", "slug", "name", "short_description", "description",
            "category", "risk_level", "risk_score", "display_order",
            "cagr_1y", "cagr_5y", "max_drawdown", "sharpe_ratio",
            "metrics_as_of", "metrics_source", "version",
        ]
        read_only_fields = fields


class PortfolioBundleAllocationSerializer(serializers.ModelSerializer):
    bundle_detail = ClientBundleSerializer(source="bundle", read_only=True)
    bundle_name = serializers.CharField(source="bundle.name", read_only=True)
    bundle_slug = serializers.CharField(source="bundle.slug", read_only=True)
    estimated_value = serializers.SerializerMethodField()

    class Meta:
        model = PortfolioBundleAllocation
        fields = [
            "id", "bundle", "bundle_name", "bundle_slug", "bundle_detail",
            "target_weight", "pending_target_weight", "synced_bundle_version",
            "enabled", "estimated_value",
        ]
        read_only_fields = ["id", "synced_bundle_version"]

    def get_estimated_value(self, obj):
        cache = self.__dict__.setdefault("_eq_cache", {})
        pid = obj.portfolio_id
        if pid not in cache:
            from apps.accounting.services import portfolio_equity
            cache[pid] = portfolio_equity(obj.portfolio, refresh=False)["equity"]
        equity = cache[pid]
        w = obj.target_weight if obj.enabled else Decimal("0")
        return float(round(equity * w, 2))


class PortfolioSerializer(serializers.ModelSerializer):
    allocations = AllocationSerializer(many=True, read_only=True)
    bundle_allocations = PortfolioBundleAllocationSerializer(many=True, read_only=True)
    pending_allocation_changes = serializers.SerializerMethodField()
    pending_bundle_changes = serializers.SerializerMethodField()
    # Solo las cuentas activas: las desvinculadas (trading_enabled=False) se conservan como historial
    # y se listan en GET broker-accounts, pero no cuentan como broker conectado.
    broker_accounts = serializers.SerializerMethodField()
    current_value = serializers.SerializerMethodField()
    equity_source = serializers.SerializerMethodField()
    equity_synced_at = serializers.SerializerMethodField()
    initial_value = serializers.SerializerMethodField()
    net_contributions = serializers.SerializerMethodField()
    total_pnl = serializers.SerializerMethodField()
    total_return_pct = serializers.SerializerMethodField()
    primary_broker = serializers.SerializerMethodField()
    has_disconnected_broker = serializers.SerializerMethodField()

    class Meta:
        model = Portfolio
        fields = [
            "id", "user", "kind", "management_mode", "name", "base_currency", "status",
            "trading_enabled", "rebalance_frequency", "rebalance_tolerance", "rebalance_tolerance_mode",
            "cash_sweep_enabled", "cash_sweep_symbol", "cash_sweep_buffer_pct", "cash_sweep_min_trade_usd",
            "max_gross_allocation", "paper_initial_capital",
            "follows", "rebalance_pending", "pending_sleeve_funding",
            "allocations", "pending_allocation_changes",
            "bundle_allocations", "pending_bundle_changes",
            "broker_accounts",
            "current_value", "equity_source", "equity_synced_at", "initial_value", "net_contributions", "total_pnl", "total_return_pct", "primary_broker", "has_disconnected_broker",
            "created_at",
        ]
        read_only_fields = ["id", "user", "created_at", "pending_sleeve_funding"]

    def to_representation(self, instance):
        data = super().to_representation(instance)
        request = self.context.get("request")
        is_staff = bool(request and getattr(request.user, "is_staff", False))
        # Caja negra total: nunca exponer bots internos a clientes no-staff en portafolios managed_bundles
        if instance.management_mode == "managed_bundles" and not is_staff:
            data["allocations"] = []
            data["pending_allocation_changes"] = {
                "pending_changes": [],
                "estimated_apply_date": None,
                "apply_trigger": None,
            }
            data["pending_sleeve_funding"] = {}
        return data

    def _equity(self, obj):
        # Saldo del broker si está sincronizado; si no, equity contable (sin refrescar cotizaciones).
        cache = self.__dict__.setdefault("_equity_cache", {})
        if obj.pk not in cache:
            from apps.accounting.services import portfolio_equity
            cache[obj.pk] = portfolio_equity(obj, refresh=False)
        return cache[obj.pk]

    def get_pending_allocation_changes(self, obj):
        return pending_changes_payload(obj)

    def get_pending_bundle_changes(self, obj):
        from apps.portfolios.bundles import pending_bundle_changes_payload
        return pending_bundle_changes_payload(obj)

    def get_current_value(self, obj):
        return float(self._equity(obj)["equity"])

    def get_equity_source(self, obj):
        return self._equity(obj)["source"]

    def get_equity_synced_at(self, obj):
        return self._equity(obj)["synced_at"]

    def get_initial_value(self, obj):
        # Capital al crear el portafolio o al vincular el broker.
        return float(obj.paper_initial_capital)

    def get_net_contributions(self, obj):
        from apps.accounting.services import net_cash_flows
        return float(net_cash_flows(obj))

    def get_total_pnl(self, obj):
        # Ganancia real: lo que hay menos lo que se aportó (inicial + depósitos - retiros).
        curr = self.get_current_value(obj)
        return float(round(curr - self.get_initial_value(obj) - self.get_net_contributions(obj), 2))

    def get_total_return_pct(self, obj):
        # Rendimiento ponderado en el tiempo: no se ve afectado por depósitos ni retiros.
        from apps.accounting.services import equity_series, time_weighted_return
        return float(round(time_weighted_return(equity_series(obj)) * 100, 2))

    def get_broker_accounts(self, obj):
        return BrokerAccountSerializer(obj.broker_accounts.filter(trading_enabled=True), many=True).data

    def get_primary_broker(self, obj):
        b = obj.broker_accounts.filter(trading_enabled=True).first()
        return BrokerAccountSerializer(b).data if b else None

    def get_has_disconnected_broker(self, obj):
        from apps.brokers.services import has_blocking_disconnected_broker
        return has_blocking_disconnected_broker(obj)



class RecommendedAllocationSerializer(serializers.ModelSerializer):
    strategy_slug = serializers.CharField(source="strategy.slug", read_only=True)
    strategy_name = serializers.CharField(source="strategy.name", read_only=True)
    strategy_kind = serializers.CharField(source="strategy.kind", read_only=True)

    class Meta:
        model = RecommendedAllocation
        fields = ["id", "strategy", "strategy_slug", "strategy_name", "strategy_kind", "target_weight"]


class RecommendedPortfolioSerializer(serializers.ModelSerializer):
    allocations = RecommendedAllocationSerializer(many=True, read_only=True)
    total_weight = serializers.SerializerMethodField()
    subscribed_portfolios_count = serializers.SerializerMethodField()
    outdated_portfolios_count = serializers.SerializerMethodField()
    live_track_record = serializers.SerializerMethodField()

    class Meta:
        model = RecommendedPortfolio
        fields = [
            "id", "slug", "name", "short_description", "description",
            "category", "risk_level", "risk_score",
            "rebalance_frequency", "rebalance_tolerance", "rebalance_tolerance_mode",
            "is_active", "is_published", "display_order",
            "cagr_1y", "cagr_5y", "max_drawdown", "sharpe_ratio",
            "metrics_as_of", "metrics_source", "backtest_summary",
            "version", "allocations",
            "total_weight", "subscribed_portfolios_count", "outdated_portfolios_count",
            "live_track_record",
            "created_at", "updated_at",
        ]
        read_only_fields = ["id", "version", "created_at", "updated_at"]

    def get_live_track_record(self, obj):
        from apps.accounting.models import BundleNavDaily
        from apps.accounting.nav_tracker import summarize_nav_history
        rows = BundleNavDaily.objects.filter(bundle=obj).order_by("date")
        return summarize_nav_history(rows)

    def get_total_weight(self, obj):
        return float(round(sum((a.target_weight for a in obj.allocations.all()), Decimal("0")), 4))

    def _active_links(self, obj):
        cache = self.__dict__.setdefault("_links_cache", {})
        if obj.pk not in cache:
            links = list(
                PortfolioBundleAllocation.objects.filter(
                    bundle=obj,
                    portfolio__management_mode="managed_bundles",
                    portfolio__status="active",
                )
            )
            cache[obj.pk] = [
                l for l in links
                if (l.enabled and l.target_weight > 0)
                or (l.pending_target_weight is not None and l.pending_target_weight > 0)
            ]
        return cache[obj.pk]

    def get_subscribed_portfolios_count(self, obj):
        return len(self._active_links(obj))

    def get_outdated_portfolios_count(self, obj):
        return sum(1 for l in self._active_links(obj) if l.synced_bundle_version < obj.version)


AdminBundleSerializer = RecommendedPortfolioSerializer


class ClientPlatformConfigSerializer(serializers.ModelSerializer):
    class Meta:
        model = ClientPlatformConfig
        fields = [
            "id",
            "default_rebalance_frequency",
            "default_rebalance_tolerance",
            "default_rebalance_tolerance_mode",
            "default_cash_sweep_enabled",
            "default_cash_sweep_symbol",
            "default_cash_sweep_buffer_pct",
            "default_cash_sweep_min_trade_usd",
            "updated_at",
        ]
        read_only_fields = ["id", "updated_at"]
