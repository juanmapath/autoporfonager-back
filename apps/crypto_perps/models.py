from decimal import Decimal
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models
from core.models import TimeStampedModel, ImmutableModel
from core.crypto import encrypt_json, decrypt_json


class CryptoExchangeSymbol(TimeStampedModel):
    """
    Global catalog of Binance USD-M Perpetual USDT contracts with cached
    /fapi/v1/exchangeInfo filters and monthly-rotation liquidity metrics.
    """
    symbol = models.CharField(max_length=32, unique=True, db_index=True)
    tier = models.CharField(max_length=32, default="Custom")
    is_recommended = models.BooleanField(default=False)
    contract_status = models.CharField(max_length=24, default="TRADING")
    tick_size = models.DecimalField(max_digits=18, decimal_places=10, default=Decimal("0.01"))
    step_size = models.DecimalField(max_digits=18, decimal_places=10, default=Decimal("0.001"))
    min_qty = models.DecimalField(max_digits=18, decimal_places=10, default=Decimal("0.001"))
    min_notional = models.DecimalField(max_digits=14, decimal_places=4, default=Decimal("5.0"))
    price_precision = models.PositiveSmallIntegerField(default=2)
    qty_precision = models.PositiveSmallIntegerField(default=3)
    onboard_date = models.DateTimeField(null=True, blank=True)
    vol_24h_usd = models.DecimalField(max_digits=20, decimal_places=2, default=Decimal("0"))
    avg_funding_30d = models.DecimalField(max_digits=12, decimal_places=8, default=Decimal("0"))
    last_mark_price = models.DecimalField(max_digits=20, decimal_places=8, default=Decimal("0"))
    last_mark_updated_at = models.DateTimeField(null=True, blank=True)
    warmup_bars = models.PositiveIntegerField(default=0)
    last_synced_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["symbol"]

    def __str__(self):
        return f"{self.symbol} ({self.tier})"


class CryptoCandle(TimeStampedModel):
    """Shared global 8h OHLCV + Funding Rate candles from Binance USD-M Futures."""
    symbol = models.ForeignKey(CryptoExchangeSymbol, on_delete=models.CASCADE, related_name="candles")
    open_time = models.DateTimeField(db_index=True)
    close_time = models.DateTimeField()
    open = models.DecimalField(max_digits=20, decimal_places=8)
    high = models.DecimalField(max_digits=20, decimal_places=8)
    low = models.DecimalField(max_digits=20, decimal_places=8)
    close = models.DecimalField(max_digits=20, decimal_places=8)
    volume = models.DecimalField(max_digits=24, decimal_places=4, default=Decimal("0"))
    funding_rate = models.DecimalField(max_digits=12, decimal_places=8, default=Decimal("0"))
    is_closed = models.BooleanField(default=True, db_index=True)

    class Meta:
        unique_together = ("symbol", "open_time")
        ordering = ["open_time"]
        indexes = [models.Index(fields=["symbol", "-open_time"])]

    def __str__(self):
        return f"{self.symbol.symbol} 8h @ {self.open_time.isoformat()} C={self.close}"


class CryptoCredential(TimeStampedModel):
    """Encrypted Binance Futures API credentials (isolated from Stocks BrokerCredential)."""
    ENV_CHOICES = (
        ("testnet", "Binance Futures Testnet"),
        ("live", "Binance Futures Live"),
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="crypto_credentials",
    )
    label = models.CharField(max_length=64, default="Binance USD-M Futures")
    environment = models.CharField(max_length=16, choices=ENV_CHOICES, default="testnet")
    secret_encrypted = models.BinaryField()
    key_fingerprint = models.CharField(max_length=16, blank=True)

    def set_secrets(self, api_key: str, api_secret: str):
        self.secret_encrypted = encrypt_json({"api_key": api_key.strip(), "api_secret": api_secret.strip()})
        k = api_key.strip()
        self.key_fingerprint = k[-4:] if len(k) >= 4 else "••••"

    def get_secrets(self) -> dict:
        if not self.secret_encrypted:
            return {}
        return decrypt_json(bytes(self.secret_encrypted))

    @property
    def is_archived(self) -> bool:
        return not self.secret_encrypted

    def archive(self):
        self.secret_encrypted = b""
        self.save(update_fields=["secret_encrypted", "updated_at"])

    def __str__(self):
        return f"{self.user.email} - {self.label} ({self.environment}) [***{self.key_fingerprint}]"


class CryptoBundle(TimeStampedModel):
    """
    Motor Inteligente Crypto 24/7 administrado por Staff y ofrecido a clientes
    en modo caja negra 100% automático sobre perpetuos USDT.
    """
    CATEGORY_CHOICES = (
        ("trend", "Tendencia"),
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
    SIZING_CHOICES = (
        ("equal_weight", "Equal Weight (1/N)"),
        ("vol_target", "Volatility Target"),
        ("vol_target_dd", "Vol Target + DD Scaling"),
    )

    # Identidad comercial
    slug = models.SlugField(unique=True, max_length=64)
    name = models.CharField(max_length=128)
    short_description = models.CharField(max_length=280, blank=True)
    description = models.TextField(blank=True)
    category = models.CharField(max_length=32, choices=CATEGORY_CHOICES, default="trend")
    risk_level = models.CharField(max_length=32, choices=RISK_LEVEL_CHOICES, default="moderate")
    risk_score = models.PositiveSmallIntegerField(default=3, help_text="Escala 1 (bajo) a 5 (alto)")
    display_order = models.PositiveIntegerField(default=0)
    is_active = models.BooleanField(default=True)
    is_published = models.BooleanField(default=False, help_text="Visible y seleccionable por clientes")

    # Métricas visibles al cliente (puntos porcentuales, ej. 42.50 = 42.50%)
    cagr_1y = models.DecimalField(max_digits=8, decimal_places=2, null=True, blank=True)
    cagr_5y = models.DecimalField(max_digits=8, decimal_places=2, null=True, blank=True)
    max_drawdown = models.DecimalField(max_digits=8, decimal_places=2, null=True, blank=True)
    sharpe_ratio = models.DecimalField(max_digits=6, decimal_places=2, null=True, blank=True)
    metrics_as_of = models.DateField(null=True, blank=True)
    metrics_source = models.CharField(max_length=16, choices=METRICS_SOURCE_CHOICES, default="manual")

    # Configuración técnica cerrada por el Admin (oculta al cliente)
    strategy_code = models.CharField(max_length=64, default="tf_210_atrsl")
    strategy_params = models.JSONField(default=dict, blank=True)
    sizing_mode = models.CharField(max_length=24, choices=SIZING_CHOICES, default="vol_target_dd")
    nominal_leverage = models.PositiveSmallIntegerField(default=3)
    target_annual_vol = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("0.4500"))
    vol_lookback_bars = models.PositiveIntegerField(default=90)
    max_asset_weight = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("0.3000"))
    max_gross_leverage = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("1.2500"))
    dd_scale_1 = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("0.1500"))
    dd_scale_2 = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("0.2500"))
    cold_start_max_age_bars = models.PositiveIntegerField(default=15)
    cold_start_max_ext_atr = models.DecimalField(max_digits=6, decimal_places=2, default=Decimal("2.00"))

    # Universo de pares perpetuos USDT gestionado por Admin
    symbols = models.ManyToManyField(CryptoExchangeSymbol, blank=True, related_name="crypto_bundles")

    # Control de versiones internas para propagación controlada
    version = models.PositiveIntegerField(default=1)
    updated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="+",
    )

    class Meta:
        ordering = ["display_order", "name"]

    def __str__(self):
        return f"{self.name} ({self.slug}) v{self.version}"


class CryptoPortfolio(TimeStampedModel):
    """
    Isolated 24/7 Crypto Perpetual Futures portfolio running TF_210_ATRSL.
    Multiple portfolios can run simultaneously (e.g. Paper vol_target_dd vs Live equal_weight)
    sharing global CryptoCandle downloads.
    """
    ENV_CHOICES = (
        ("paper_live_data", "Paper (Datos Reales Binance fapi)"),
        ("testnet", "Binance Futures Testnet"),
        ("live", "Binance Futures Live"),
    )
    SIZING_CHOICES = (
        ("equal_weight", "Equal Weight (1/N)"),
        ("vol_target", "Volatility Target"),
        ("vol_target_dd", "Vol Target + DD Scaling"),
    )
    MANAGEMENT_MODE_CHOICES = (
        ("managed_bundle", "Motor Inteligente (Managed Bundle)"),
        ("custom", "Configuración Avanzada (Staff / Custom)"),
    )

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="crypto_portfolios",
    )
    name = models.CharField(max_length=128)
    management_mode = models.CharField(
        max_length=24,
        choices=MANAGEMENT_MODE_CHOICES,
        default="custom",
        db_index=True,
    )
    bundle = models.ForeignKey(
        CryptoBundle,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="portfolios",
    )
    synced_bundle_version = models.PositiveIntegerField(default=1)
    strategy_code = models.CharField(max_length=64, default="tf_210_atrsl")
    strategy_params = models.JSONField(default=dict, blank=True)

    environment = models.CharField(max_length=24, choices=ENV_CHOICES, default="paper_live_data")
    credential = models.ForeignKey(
        CryptoCredential,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="portfolios",
    )
    trading_enabled = models.BooleanField(default=False)
    sizing_mode = models.CharField(max_length=24, choices=SIZING_CHOICES, default="equal_weight")

    # Capital & Equity tracking (USDT)
    initial_capital_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("1000.0000"))
    net_transfers_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("0.0000"))
    cash_balance_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("1000.0000"))
    equity_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("1000.0000"))
    peak_equity_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("1000.0000"))

    # Strategy & Risk configuration (Section 5 of Spec)
    nominal_leverage = models.PositiveSmallIntegerField(default=3)
    target_annual_vol = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("0.4500"))
    vol_lookback_bars = models.PositiveIntegerField(default=90)
    max_asset_weight = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("0.3000"))
    max_gross_leverage = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("1.2500"))
    dd_scale_1 = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("0.1500"))
    dd_scale_2 = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("0.2500"))

    # Empirical Smart Cold-Start filter parameters
    cold_start_max_age_bars = models.PositiveIntegerField(default=15)
    cold_start_max_ext_atr = models.DecimalField(max_digits=6, decimal_places=2, default=Decimal("2.00"))

    # Notifications per portfolio
    telegram_enabled = models.BooleanField(default=True)
    telegram_chat_id = models.CharField(max_length=64, blank=True)

    # Telemetry & health
    last_health = models.JSONField(default=dict, blank=True)
    last_dd_alert_level = models.PositiveSmallIntegerField(default=0)  # 0, 1 (-15%), 2 (-25%)
    last_synced_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def clean(self):
        super().clean()
        if self.pk is None and self.user_id:
            user = self.user
            if not user.is_staff or user.plan_id is not None:
                plan = user.effective_plan
                if not plan.allow_crypto:
                    raise ValidationError("Tu plan actual no tiene habilitado el módulo Crypto 24/7.")
                if self.environment == "live":
                    live_count = CryptoPortfolio.objects.filter(user=user, environment="live").count()
                    if live_count >= plan.max_live_crypto_portfolios:
                        raise ValidationError(
                            f"Límite de plan alcanzado: máximo {plan.max_live_crypto_portfolios} portafolio(s) Crypto Live."
                        )
                elif self.environment == "paper_live_data":
                    paper_count = CryptoPortfolio.objects.filter(user=user, environment="paper_live_data").count()
                    if paper_count >= plan.max_paper_crypto_portfolios:
                        raise ValidationError(
                            f"Límite de plan alcanzado: máximo {plan.max_paper_crypto_portfolios} portafolio(s) Crypto Paper."
                        )

    def save(self, *args, **kwargs):
        if self.pk is None:
            self.clean()
        super().save(*args, **kwargs)

    @property
    def current_drawdown_pct(self) -> float:
        peak = float(max(self.peak_equity_usdt, self.equity_usdt, Decimal("0")))
        if peak <= 0:
            return 0.0
        return max(0.0, (peak - float(self.equity_usdt)) / peak)

    def __str__(self):
        return f"{self.name} [{self.environment}] ({self.sizing_mode})"


class CryptoPortfolioSymbol(TimeStampedModel):
    """Per-symbol state machine inside a CryptoPortfolio."""
    STATUS_CHOICES = (
        ("active", "Active"),
        ("closing_only", "Closing Only"),
        ("disabled", "Disabled"),
    )

    portfolio = models.ForeignKey(CryptoPortfolio, on_delete=models.CASCADE, related_name="symbols")
    exchange_symbol = models.ForeignKey(
        CryptoExchangeSymbol,
        on_delete=models.CASCADE,
        related_name="portfolio_links",
    )
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default="active")

    # Live position state
    position = models.SmallIntegerField(default=0)  # +1 Long, -1 Short, 0 Flat
    qty = models.DecimalField(max_digits=20, decimal_places=8, default=Decimal("0"))
    entry_price = models.DecimalField(max_digits=20, decimal_places=8, default=Decimal("0"))
    entry_fee_usdt = models.DecimalField(max_digits=18, decimal_places=6, default=Decimal("0"))
    entry_atr = models.DecimalField(max_digits=20, decimal_places=8, default=Decimal("0"))
    entry_notional_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("0"))
    entry_time = models.DateTimeField(null=True, blank=True)
    sl_price = models.DecimalField(max_digits=20, decimal_places=8, default=Decimal("0"))
    sl_order_id = models.CharField(max_length=64, blank=True)

    # State machine flags
    blocked_long_until_reset = models.BooleanField(default=False)
    blocked_short_until_reset = models.BooleanField(default=False)
    cold_start_checked = models.BooleanField(default=False)

    # Funding & Diagnostics
    last_funding_applied_at = models.DateTimeField(null=True, blank=True)
    accumulated_funding_usdt = models.DecimalField(max_digits=18, decimal_places=6, default=Decimal("0"))
    last_diagnostics = models.JSONField(default=dict, blank=True)

    class Meta:
        unique_together = ("portfolio", "exchange_symbol")
        ordering = ["exchange_symbol__symbol"]

    def __str__(self):
        side_str = "LONG" if self.position == 1 else ("SHORT" if self.position == -1 else "FLAT")
        return f"{self.portfolio.name} | {self.exchange_symbol.symbol}: {side_str} ({self.qty})"


class CryptoCycleRun(TimeStampedModel):
    """Idempotent audit log of every 8h pre-close cycle executed for a CryptoPortfolio."""
    STATUS_CHOICES = (
        ("running", "Running"),
        ("done", "Done"),
        ("failed", "Failed"),
        ("skipped", "Skipped"),
    )
    portfolio = models.ForeignKey(CryptoPortfolio, on_delete=models.CASCADE, related_name="cycle_runs")
    bar_open_time = models.DateTimeField(db_index=True)
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default="running")
    equity_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("0"))
    dd_scale = models.DecimalField(max_digits=6, decimal_places=4, default=Decimal("1.0000"))
    actions_summary = models.JSONField(default=dict, blank=True)
    errors = models.JSONField(default=list, blank=True)
    duration_seconds = models.FloatField(default=0.0)

    class Meta:
        unique_together = ("portfolio", "bar_open_time")
        ordering = ["-bar_open_time"]

    def __str__(self):
        return f"Cycle {self.portfolio.name} @ {self.bar_open_time.isoformat()} [{self.status}]"


class CryptoOrder(TimeStampedModel):
    """Order execution record (MARKET entries/exits and STOP_MARKET protections)."""
    PURPOSE_CHOICES = (
        ("entry", "Entry"),
        ("exit_signal", "Signal Exit"),
        ("stop_loss", "Catastrophic Stop Loss"),
        ("kill_switch", "Kill Switch Flatten"),
    )
    STATUS_CHOICES = (
        ("new", "New / Active"),
        ("filled", "Filled"),
        ("cancelled", "Cancelled"),
        ("rejected", "Rejected"),
    )

    portfolio = models.ForeignKey(CryptoPortfolio, on_delete=models.CASCADE, related_name="orders")
    cycle_run = models.ForeignKey(CryptoCycleRun, on_delete=models.SET_NULL, null=True, blank=True, related_name="orders")
    exchange_symbol = models.ForeignKey(CryptoExchangeSymbol, on_delete=models.CASCADE)
    client_order_id = models.CharField(max_length=64, unique=True)
    exchange_order_id = models.CharField(max_length=64, blank=True)
    purpose = models.CharField(max_length=24, choices=PURPOSE_CHOICES, default="entry")
    order_type = models.CharField(max_length=24, default="MARKET")
    side = models.CharField(max_length=8)  # BUY / SELL
    reduce_only = models.BooleanField(default=False)
    qty = models.DecimalField(max_digits=20, decimal_places=8)
    stop_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    decision_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    fill_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    fee_usdt = models.DecimalField(max_digits=16, decimal_places=6, default=Decimal("0"))
    slippage_bps = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default="new")
    raw_response = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.portfolio.name} {self.side} {self.qty} {self.exchange_symbol.symbol} [{self.order_type}:{self.status}]"


class CryptoTrade(ImmutableModel):
    """Completed round-trip trade audit record with slippage and funding breakdown."""
    EXIT_REASONS = (
        ("signal", "Signal Exit"),
        ("sl", "Stop Loss Hit"),
        ("kill_switch", "Kill Switch"),
        ("manual", "Manual Close"),
    )
    portfolio = models.ForeignKey(CryptoPortfolio, on_delete=models.CASCADE, related_name="trades")
    exchange_symbol = models.ForeignKey(CryptoExchangeSymbol, on_delete=models.CASCADE)
    side = models.SmallIntegerField()  # +1 Long, -1 Short
    qty = models.DecimalField(max_digits=20, decimal_places=8)
    entry_price = models.DecimalField(max_digits=20, decimal_places=8)
    exit_price = models.DecimalField(max_digits=20, decimal_places=8)
    entry_decision_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    exit_decision_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    entry_time = models.DateTimeField()
    exit_time = models.DateTimeField(db_index=True)
    gross_pnl_usdt = models.DecimalField(max_digits=18, decimal_places=6, default=Decimal("0"))
    fees_usdt = models.DecimalField(max_digits=18, decimal_places=6, default=Decimal("0"))
    funding_usdt = models.DecimalField(max_digits=18, decimal_places=6, default=Decimal("0"))
    net_pnl_usdt = models.DecimalField(max_digits=18, decimal_places=6, default=Decimal("0"))
    return_pct = models.DecimalField(max_digits=10, decimal_places=4, default=Decimal("0"))
    exit_reason = models.CharField(max_length=24, choices=EXIT_REASONS, default="signal")

    class Meta:
        ordering = ["-exit_time"]

    def __str__(self):
        s = "LONG" if self.side == 1 else "SHORT"
        return f"Trade {self.exchange_symbol.symbol} {s} {self.net_pnl_usdt:+.2f} USDT ({self.exit_reason})"


class CryptoEquitySnapshot(TimeStampedModel):
    """Mark-to-market equity curve snapshot recorded every 8h cycle (and watchdog milestones)."""
    portfolio = models.ForeignKey(CryptoPortfolio, on_delete=models.CASCADE, related_name="equity_snapshots")
    timestamp = models.DateTimeField(db_index=True)
    equity_usdt = models.DecimalField(max_digits=18, decimal_places=4)
    cash_balance_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("0"))
    unrealized_pnl_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("0"))
    gross_notional_usdt = models.DecimalField(max_digits=18, decimal_places=4, default=Decimal("0"))
    drawdown_pct = models.DecimalField(max_digits=8, decimal_places=4, default=Decimal("0"))
    open_positions_count = models.PositiveSmallIntegerField(default=0)
    source = models.CharField(max_length=24, default="cycle_8h")

    class Meta:
        ordering = ["-timestamp"]
        indexes = [models.Index(fields=["portfolio", "-timestamp"])]

    def __str__(self):
        return f"CryptoEq {self.portfolio.name} @ {self.timestamp.isoformat()}: {self.equity_usdt} USDT"


class CryptoCashFlow(ImmutableModel):
    """
    Audited external transfers (deposits/withdrawals into Binance Futures wallet)
    and real FUNDING_FEE income events synced idempotently by Binance tranId.
    """
    FLOW_TYPES = (
        ("deposit", "Futures Transfer In (Deposit)"),
        ("withdrawal", "Futures Transfer Out (Withdrawal)"),
        ("funding_fee", "Funding Fee Settlement"),
    )
    portfolio = models.ForeignKey(CryptoPortfolio, on_delete=models.CASCADE, related_name="cash_flows")
    flow_type = models.CharField(max_length=24, choices=FLOW_TYPES, db_index=True)
    symbol = models.CharField(max_length=32, blank=True)
    amount_usdt = models.DecimalField(max_digits=18, decimal_places=6)
    asset = models.CharField(max_length=16, default="USDT")
    tran_id = models.CharField(max_length=64)
    occurred_at = models.DateTimeField(db_index=True)
    raw = models.JSONField(default=dict, blank=True)

    class Meta:
        unique_together = ("portfolio", "flow_type", "tran_id")
        ordering = ["-occurred_at"]

    def __str__(self):
        return f"{self.portfolio.name} {self.flow_type} {self.amount_usdt:+.4f} {self.asset} ({self.symbol or 'WALLET'})"


class CryptoBundleNavDaily(TimeStampedModel):
    """
    Track record real diario (NAV índice base 100) de cada Motor Inteligente Crypto (CryptoBundle),
    construido a partir del desempeño mark-to-market ajustado por transferencias de sus portafolios.
    """
    bundle = models.ForeignKey(CryptoBundle, on_delete=models.CASCADE, related_name="nav_history")
    date = models.DateField(db_index=True)
    nav = models.DecimalField(max_digits=16, decimal_places=6, default=Decimal("100.000000"))
    daily_return = models.DecimalField(max_digits=12, decimal_places=8, default=Decimal("0"))
    peak_nav = models.DecimalField(max_digits=16, decimal_places=6, default=Decimal("100.000000"))
    drawdown = models.DecimalField(max_digits=10, decimal_places=6, default=Decimal("0"))
    bundle_version = models.PositiveIntegerField(default=1)
    sample_portfolios_count = models.PositiveIntegerField(default=0)
    composition_snapshot = models.JSONField(default=dict, blank=True)

    class Meta:
        unique_together = ("bundle", "date")
        ordering = ["-date"]
        indexes = [models.Index(fields=["bundle", "-date"])]

    def __str__(self):
        return f"CryptoBundleNAV {self.bundle.slug} @ {self.date}: {self.nav:.2f} ({self.daily_return * 100:+.2f}%)"


