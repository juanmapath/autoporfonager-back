from django.db import models
from django.db.models import Q
from django.conf import settings
from django.core.exceptions import ValidationError
from core.models import TimeStampedModel
from apps.strategies.models import Strategy, StrategyVersion


class RecommendedPortfolio(TimeStampedModel):
    """
    Motor Inteligente (StrategyBundle): bolsa curada de estrategias/bots con pesos internos,
    métricas de referencia y metadatos comerciales visibles para clientes.
    """
    REBALANCE_FREQ_CHOICES = (
        ("daily", "Daily"),
        ("weekly", "Weekly (Last business day)"),
        ("monthly", "Monthly (Last business day)"),
        ("quarterly", "Quarterly (Last business day)"),
        ("quarterly_earnings", "Quarterly after earnings (Feb/May/Aug/Nov, last business day)"),
        ("never", "Never / Signal Trigger Only"),
    )
    TOLERANCE_MODE_CHOICES = (
        ("relative", "Relative Drift"),
        ("absolute", "Absolute Drift"),
    )
    CATEGORY_CHOICES = (
        ("growth", "Crecimiento"),
        ("balanced", "Balanceado"),
        ("defensive", "Defensivo"),
        ("tactical", "Táctico / Dinámico"),
    )
    RISK_LEVEL_CHOICES = (
        ("conservative", "Conservador"),
        ("moderate", "Moderado"),
        ("growth", "Crecimiento"),
        ("aggressive", "Agresivo"),
    )
    METRICS_SOURCE_CHOICES = (
        ("manual", "Manual"),
        ("backtest", "Backtest"),
        ("hybrid", "Backtest + Ajustado"),
    )

    slug = models.SlugField(unique=True, max_length=64)
    name = models.CharField(max_length=128)
    short_description = models.CharField(max_length=280, blank=True)
    description = models.TextField(blank=True)
    category = models.CharField(max_length=32, choices=CATEGORY_CHOICES, default="growth")
    risk_level = models.CharField(max_length=32, choices=RISK_LEVEL_CHOICES, default="moderate")
    risk_score = models.PositiveSmallIntegerField(default=3, help_text="Escala 1 (bajo) a 5 (alto)")
    rebalance_frequency = models.CharField(max_length=32, choices=REBALANCE_FREQ_CHOICES, default="monthly")
    rebalance_tolerance = models.DecimalField(max_digits=7, decimal_places=4, default=0.1000)
    rebalance_tolerance_mode = models.CharField(max_length=16, choices=TOLERANCE_MODE_CHOICES, default="relative")
    is_active = models.BooleanField(default=True)
    is_published = models.BooleanField(default=False, help_text="Visible y seleccionable por clientes")
    display_order = models.PositiveIntegerField(default=0)

    # Métricas mostradas al cliente (en puntos porcentuales, p. ej. 24.50 = 24.50%)
    cagr_1y = models.DecimalField(max_digits=8, decimal_places=2, null=True, blank=True)
    cagr_5y = models.DecimalField(max_digits=8, decimal_places=2, null=True, blank=True)
    max_drawdown = models.DecimalField(max_digits=8, decimal_places=2, null=True, blank=True)
    sharpe_ratio = models.DecimalField(max_digits=6, decimal_places=2, null=True, blank=True)
    metrics_as_of = models.DateField(null=True, blank=True)
    metrics_source = models.CharField(max_length=16, choices=METRICS_SOURCE_CHOICES, default="manual")
    backtest_summary = models.JSONField(default=dict, blank=True, help_text="Último desglose por bot del backtest combinado")

    # Control de versiones internas para propagación controlada a portafolios de clientes
    version = models.PositiveIntegerField(default=1)
    updated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="+"
    )

    class Meta:
        ordering = ["display_order", "name"]

    def __str__(self):
        return f"{self.name} ({self.slug}) v{self.version}"


# Alias semántico para código nuevo
StrategyBundle = RecommendedPortfolio


class RecommendedAllocation(TimeStampedModel):
    recommended = models.ForeignKey(RecommendedPortfolio, on_delete=models.CASCADE, related_name="allocations")
    strategy = models.ForeignKey(Strategy, on_delete=models.CASCADE)
    target_weight = models.DecimalField(max_digits=7, decimal_places=4)

    class Meta:
        unique_together = ("recommended", "strategy")

    def __str__(self):
        return f"{self.recommended.name} - {self.strategy.name}: {self.target_weight * 100}%"


StrategyBundleItem = RecommendedAllocation


class ClientPlatformConfig(TimeStampedModel):
    """
    Política operativa por defecto administrada por Staff para portafolios de clientes
    en modo `managed_bundles` (Motores Inteligentes). Singleton (pk=1).
    """
    default_rebalance_frequency = models.CharField(
        max_length=32, choices=RecommendedPortfolio.REBALANCE_FREQ_CHOICES, default="monthly"
    )
    default_rebalance_tolerance = models.DecimalField(max_digits=7, decimal_places=4, default=0.1000)
    default_rebalance_tolerance_mode = models.CharField(
        max_length=16, choices=RecommendedPortfolio.TOLERANCE_MODE_CHOICES, default="relative"
    )
    default_cash_sweep_enabled = models.BooleanField(default=True)
    default_cash_sweep_symbol = models.CharField(
        max_length=16, default="SGOV", choices=(("SGOV", "SGOV"), ("BIL", "BIL"), ("USFR", "USFR"))
    )
    default_cash_sweep_buffer_pct = models.DecimalField(max_digits=7, decimal_places=4, default=0.0200)
    default_cash_sweep_min_trade_usd = models.DecimalField(max_digits=12, decimal_places=2, default=500)
    updated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="+"
    )

    @classmethod
    def get_solo(cls) -> "ClientPlatformConfig":
        obj = cls.objects.order_by("id").first()
        if obj is None:
            obj = cls.objects.create()
        return obj

    def __str__(self):
        return (
            f"ClientPlatformConfig ({self.default_rebalance_frequency}, "
            f"tol={self.default_rebalance_tolerance}, sweep={self.default_cash_sweep_enabled})"
        )


class Portfolio(TimeStampedModel):
    KIND_CHOICES = (
        ("live", "Live (Real Money)"),
        ("paper", "Paper (Simulated)"),
        ("sandbox", "Sandbox (Staff Broker Paper)"),
    )
    STATUS_CHOICES = (
        ("active", "Active"),
        ("suspended", "Suspended"),
        ("closed", "Closed"),
    )
    REBALANCE_FREQ_CHOICES = (
        ("daily", "Daily"),
        ("weekly", "Weekly (Last business day)"),
        ("monthly", "Monthly (Last business day)"),
        ("quarterly", "Quarterly (Last business day)"),
        ("quarterly_earnings", "Quarterly after earnings (Feb/May/Aug/Nov, last business day)"),
        ("never", "Never / Signal Trigger Only"),
    )
    TOLERANCE_MODE_CHOICES = (
        ("relative", "Relative Drift"),
        ("absolute", "Absolute Drift"),
    )
    MANAGEMENT_MODE_CHOICES = (
        ("managed_bundles", "Motores Inteligentes (Managed Bundles)"),
        ("custom_bots", "Bots Individuales (Staff / Avanzado)"),
    )

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="portfolios")
    kind = models.CharField(max_length=16, choices=KIND_CHOICES, default="paper")
    management_mode = models.CharField(
        max_length=24, choices=MANAGEMENT_MODE_CHOICES, default="custom_bots", db_index=True
    )
    name = models.CharField(max_length=128)
    base_currency = models.CharField(max_length=8, default="USD")
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default="active")
    trading_enabled = models.BooleanField(default=True)
    rebalance_frequency = models.CharField(max_length=32, choices=REBALANCE_FREQ_CHOICES, default="daily")
    rebalance_tolerance = models.DecimalField(max_digits=7, decimal_places=4, default=0.1000)
    rebalance_tolerance_mode = models.CharField(max_length=16, choices=TOLERANCE_MODE_CHOICES, default="relative")
    max_gross_allocation = models.DecimalField(max_digits=7, decimal_places=4, default=1.0000)
    paper_initial_capital = models.DecimalField(max_digits=16, decimal_places=2, default=100000.00)
    paper_commission_model = models.JSONField(default=dict, blank=True)
    follows = models.ForeignKey(RecommendedPortfolio, on_delete=models.SET_NULL, null=True, blank=True)
    rebalance_pending = models.BooleanField(default=False)
    # Faltante de fondeo de un cambio de pesos incremental: {strategy_id: importe}. Se completa con un
    # reajuste completo en la proxima fecha de rebalanceo del portafolio (o un rebalanceo manual).
    pending_sleeve_funding = models.JSONField(default=dict, blank=True)
    # Cash sweep: invierte en T-bills el efectivo libre (ver apps/trading/cash_sweep.py)
    cash_sweep_enabled = models.BooleanField(default=False)
    cash_sweep_symbol = models.CharField(
        max_length=16, default="SGOV", choices=(("SGOV", "SGOV"), ("BIL", "BIL"), ("USFR", "USFR")),
    )
    cash_sweep_buffer_pct = models.DecimalField(max_digits=7, decimal_places=4, default=0.0200)
    cash_sweep_min_trade_usd = models.DecimalField(max_digits=12, decimal_places=2, default=500)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["user"],
                condition=Q(kind="live") & ~Q(status="closed"),
                name="one_live_portfolio_per_user",
            )
        ]

    def clean(self):
        super().clean()
        if self.pk is None and self.user_id:
            user = self.user
            plan = user.effective_plan
            if self.kind == "live":
                active_lives = Portfolio.objects.filter(user=user, kind="live").exclude(status="closed").count()
                if active_lives >= plan.max_live_portfolios:
                    raise ValidationError(f"Plan limit exceeded: Maximum {plan.max_live_portfolios} active Live portfolio allowed.")
            elif self.kind == "paper":
                active_papers = Portfolio.objects.filter(user=user, kind="paper").exclude(status="closed").count()
                if active_papers >= plan.max_paper_portfolios:
                    raise ValidationError(f"Plan limit exceeded: Maximum {plan.max_paper_portfolios} Paper portfolios allowed.")

    def save(self, *args, **kwargs):
        self.clean()
        super().save(*args, **kwargs)

    def calculate_drift_metrics(self):
        """
        Calculates current vs target allocation drift across all sleeves in this portfolio.
        Returns a dict with total_equity, allocations breakdown, and overall rebalance_needed boolean.
        """
        from decimal import Decimal
        from apps.accounting.models import LogicalPosition
        from apps.marketdata.models import LatestQuote

        from apps.accounting.services import portfolio_equity
        total_equity = portfolio_equity(self)["equity"]
        
        allocations = self.allocations.filter(enabled=True).select_related("strategy")
        breakdown = []
        any_breached = False

        total_positions_val = Decimal("0.0")
        # First calculate current values of all sleeves
        sleeve_values = {}
        for alloc in allocations:
            positions = LogicalPosition.objects.filter(portfolio=self, strategy=alloc.strategy)
            val = Decimal("0.0")
            for pos in positions:
                lq = LatestQuote.objects.filter(instrument=pos.instrument).first()
                price = lq.price if lq else Decimal("100.00")
                val += pos.qty * price
            sleeve_values[alloc.id] = val
            total_positions_val += val

        effective_equity = max(total_equity, total_positions_val)

        # With per-sleeve cash accounting a sleeve is worth its cash + positions (it floats with its own PnL).
        from apps.accounting.sleeves import has_sleeve_accounts, sleeve_values as _sleeve_values
        if has_sleeve_accounts(self):
            accounted = _sleeve_values(self)
            sleeve_values = {a.id: accounted.get(a.strategy_id, {}).get("value", Decimal("0.0")) for a in allocations}
            effective_equity = total_equity

        for alloc in allocations:
            current_val = sleeve_values.get(alloc.id, Decimal("0.0"))
            current_weight = current_val / effective_equity if effective_equity > Decimal("0") else Decimal("0")
            target_weight = alloc.target_weight
            target_val = effective_equity * target_weight

            abs_drift = abs(current_weight - target_weight)
            rel_drift = abs_drift / target_weight if target_weight > Decimal("0.0001") else (Decimal("1.0") if current_val > 0 else Decimal("0"))
            
            if self.rebalance_tolerance_mode == "relative":
                breached = rel_drift > self.rebalance_tolerance
            else:
                breached = abs_drift > self.rebalance_tolerance

            if breached:
                any_breached = True

            breakdown.append({
                "allocation_id": alloc.id,
                "strategy_id": alloc.strategy_id,
                "strategy_name": alloc.strategy.name,
                "strategy_slug": alloc.strategy.slug,
                "target_weight": float(target_weight),
                "target_value": float(target_val),
                "current_value": float(current_val),
                "sleeve_value": float(current_val),
                "current_weight": float(round(current_weight, 4)),
                "absolute_drift": float(round(abs_drift, 4)),
                "relative_drift": float(round(rel_drift, 4)),
                "tolerance": float(self.rebalance_tolerance),
                "tolerance_mode": self.rebalance_tolerance_mode,
                "breached": breached,
            })

        return {
            "portfolio_id": self.id,
            "portfolio_name": self.name,
            "rebalance_frequency": self.rebalance_frequency,
            "rebalance_tolerance": float(self.rebalance_tolerance),
            "rebalance_tolerance_mode": self.rebalance_tolerance_mode,
            "total_equity": float(effective_equity),
            "rebalance_needed": any_breached,
            "allocations": breakdown,
        }

    def __str__(self):
        return f"{self.user.email} - {self.name} [{self.kind.upper()}]"


class Allocation(TimeStampedModel):
    portfolio = models.ForeignKey(Portfolio, on_delete=models.CASCADE, related_name="allocations")
    strategy = models.ForeignKey(Strategy, on_delete=models.CASCADE)
    version = models.ForeignKey(StrategyVersion, on_delete=models.SET_NULL, null=True, blank=True)
    target_weight = models.DecimalField(max_digits=7, decimal_places=4)
    broker_account = models.ForeignKey("brokers.BrokerAccount", on_delete=models.SET_NULL, null=True, blank=True)
    enabled = models.BooleanField(default=True)

    class Meta:
        unique_together = ("portfolio", "strategy")

    def __str__(self):
        return f"{self.portfolio.name} -> {self.strategy.slug}: {self.target_weight * 100}%"


class PortfolioBundleAllocation(TimeStampedModel):
    """
    Peso que un portafolio de cliente asigna a un Motor Inteligente (StrategyBundle).
    Los pesos de estrategias individuales (`Allocation`) se compilan automáticamente a partir de aquí.
    """
    portfolio = models.ForeignKey(Portfolio, on_delete=models.CASCADE, related_name="bundle_allocations")
    bundle = models.ForeignKey(RecommendedPortfolio, on_delete=models.CASCADE, related_name="portfolio_allocations")
    target_weight = models.DecimalField(max_digits=7, decimal_places=4, default=0)
    pending_target_weight = models.DecimalField(max_digits=7, decimal_places=4, null=True, blank=True)
    synced_bundle_version = models.PositiveIntegerField(default=1)
    enabled = models.BooleanField(default=True)

    class Meta:
        unique_together = ("portfolio", "bundle")
        ordering = ["bundle__display_order", "bundle__name"]

    def __str__(self):
        return f"{self.portfolio.name} -> {self.bundle.slug}: {self.target_weight * 100}% (v{self.synced_bundle_version})"


class AllocationChange(TimeStampedModel):
    """
    Cambio de peso de una estrategia. Registro de auditoria: no se borra, solo cambia de estado.
      - apply_mode="next_session": se aplico al guardar (status="applied" desde el inicio).
      - apply_mode="next_rebalance": queda "pending" hasta la proxima fecha de rebalanceo del
        portafolio (o un rebalanceo manual); un cambio nuevo para la misma estrategia lo deja
        "superseded" y el usuario puede cancelarlo ("cancelled").
    `applied` se mantiene por compatibilidad y equivale a status == "applied".
    """
    SOURCE_CHOICES = (
        ("user", "User Request"),
        ("recommended_follow", "Follow Recommended Portfolio"),
        ("bundle_allocation", "Client Bundle Allocation"),
        ("bundle_admin_sync", "Admin Bundle Sync"),
        ("admin", "Admin Override"),
    )
    APPLY_MODE_CHOICES = (
        ("next_session", "Next session"),
        ("next_rebalance", "Next portfolio rebalance"),
    )
    STATUS_CHOICES = (
        ("pending", "Pending"),
        ("applied", "Applied"),
        ("superseded", "Superseded by a newer change"),
        ("cancelled", "Cancelled"),
    )
    portfolio = models.ForeignKey(Portfolio, on_delete=models.CASCADE, related_name="allocation_changes")
    strategy = models.ForeignKey(Strategy, on_delete=models.CASCADE)
    old_weight = models.DecimalField(max_digits=7, decimal_places=4)
    new_weight = models.DecimalField(max_digits=7, decimal_places=4)
    source = models.CharField(max_length=32, choices=SOURCE_CHOICES, default="user")
    effective_at = models.DateTimeField()
    applied = models.BooleanField(default=False)
    apply_mode = models.CharField(max_length=16, choices=APPLY_MODE_CHOICES, default="next_session")
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default="pending", db_index=True)
    resolved_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["portfolio", "strategy"],
                condition=Q(status="pending"),
                name="one_pending_allocation_change_per_strategy",
            )
        ]

    def delete(self, *args, **kwargs):
        raise ValidationError("AllocationChange is an audit record and cannot be deleted; cancel it instead.")

    def __str__(self):
        return f"Change {self.portfolio.name} {self.strategy.slug}: {self.old_weight} -> {self.new_weight} [{self.status}]"
