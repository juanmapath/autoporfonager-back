from django.contrib import admin
from .models import (
    Allocation,
    AllocationChange,
    ClientPlatformConfig,
    Portfolio,
    PortfolioBundleAllocation,
    RecommendedAllocation,
    RecommendedPortfolio,
)


class AllocationInline(admin.TabularInline):
    model = Allocation
    extra = 1


class PortfolioBundleAllocationInline(admin.TabularInline):
    model = PortfolioBundleAllocation
    extra = 0


class RecommendedAllocationInline(admin.TabularInline):
    model = RecommendedAllocation
    extra = 1


@admin.register(Portfolio)
class PortfolioAdmin(admin.ModelAdmin):
    list_display = (
        "name", "user", "kind", "management_mode", "status", "rebalance_frequency",
        "rebalance_tolerance", "rebalance_tolerance_mode", "trading_enabled", "created_at"
    )
    list_filter = ("kind", "management_mode", "status", "rebalance_frequency", "rebalance_tolerance_mode", "trading_enabled")
    search_fields = ("name", "user__email", "user__username")
    inlines = [PortfolioBundleAllocationInline, AllocationInline]


@admin.register(Allocation)
class AllocationAdmin(admin.ModelAdmin):
    list_display = ("portfolio", "strategy", "target_weight", "broker_account", "enabled")
    list_filter = ("enabled", "strategy")
    search_fields = ("portfolio__name", "strategy__name")


@admin.register(AllocationChange)
class AllocationChangeAdmin(admin.ModelAdmin):
    list_display = ("portfolio", "strategy", "old_weight", "new_weight", "source", "effective_at", "applied")
    list_filter = ("source", "applied")
    search_fields = ("portfolio__name", "strategy__name")


@admin.register(RecommendedPortfolio)
class RecommendedPortfolioAdmin(admin.ModelAdmin):
    list_display = (
        "name", "slug", "category", "risk_level", "risk_score", "version",
        "is_active", "is_published", "cagr_1y", "cagr_5y", "max_drawdown", "display_order",
    )
    list_filter = ("category", "risk_level", "is_active", "is_published")
    search_fields = ("name", "slug")
    inlines = [RecommendedAllocationInline]


@admin.register(ClientPlatformConfig)
class ClientPlatformConfigAdmin(admin.ModelAdmin):
    list_display = (
        "default_rebalance_frequency", "default_rebalance_tolerance",
        "default_rebalance_tolerance_mode", "default_cash_sweep_enabled", "default_cash_sweep_symbol",
    )
