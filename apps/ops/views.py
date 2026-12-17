from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import permissions, status
from decimal import Decimal
import pandas as pd

from django.db import transaction
from django.utils.text import slugify
from apps.portfolios.models import (
    ClientPlatformConfig,
    Portfolio,
    PortfolioBundleAllocation,
    RecommendedAllocation,
    RecommendedPortfolio,
)
from apps.portfolios.serializers import (
    AdminBundleSerializer,
    ClientPlatformConfigSerializer,
    RecommendedPortfolioSerializer,
)
from apps.strategies.models import Strategy, StrategyVersion, BacktestRun
from apps.strategies.serializers import StrategySerializer, BacktestRunSerializer
from apps.strategies.backtest import BacktestEngine
from apps.risk.models import KillSwitch, FundingAlert
from apps.accounting.models import EquitySnapshot


class OpsOverviewView(APIView):
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        total_portfolios = Portfolio.objects.count()
        live_portfolios = Portfolio.objects.filter(kind="live", status="active").count()
        paper_portfolios = Portfolio.objects.filter(kind="paper", status="active").count()
        active_strategies = Strategy.objects.filter(is_active=True).exclude(kind="cash_sweep").count()
        open_alerts = FundingAlert.objects.filter(status="open").count()
        active_kill_switches = KillSwitch.objects.filter(is_active=True).count()

        # Approximate total AUM across active portfolios portably (SQLite & PostgreSQL compatible)
        total_aum = Decimal("0.00")
        for p in Portfolio.objects.filter(status="active"):
            last_snap = EquitySnapshot.objects.filter(portfolio=p).order_by("-date", "-created_at").first()
            if last_snap:
                total_aum += last_snap.total_equity
            else:
                total_aum += p.paper_initial_capital if p.kind == "paper" else Decimal("100000.00")

        if total_aum == Decimal("0.00"):
            total_aum = Decimal("100000.00")

        return Response({
            "aum_total": str(total_aum),
            "total_portfolios": total_portfolios,
            "live_portfolios": live_portfolios,
            "paper_portfolios": paper_portfolios,
            "active_strategies": active_strategies,
            "open_alerts": open_alerts,
            "active_kill_switches": active_kill_switches,
            "system_health": "NOMINAL" if active_kill_switches == 0 else "WARNING",
        })


class OpsStrategiesView(APIView):
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        from apps.strategies.signals.metadata import BOT_CATALOG
        from apps.strategies.catalog_settings import strategies_catalog_with_availability
        from apps.strategies.leverage.catalog import leverage_catalog
        from apps.fundamentals.metrics import get_metrics_catalog
        strategies = Strategy.objects.exclude(kind="cash_sweep").prefetch_related("versions")
        return Response({
            "strategies": StrategySerializer(strategies, many=True).data,
            "bot_types": BOT_CATALOG,
            "strategies_catalog": strategies_catalog_with_availability(),
            "leverage_catalog": leverage_catalog(),
            "metrics_catalog": get_metrics_catalog(),
        })

    def post(self, request):
        from apps.strategies.serializers import BotCreateSerializer
        serializer = BotCreateSerializer(data=request.data)
        if serializer.is_valid():
            bot_strategy = serializer.save()
            return Response(StrategySerializer(bot_strategy).data, status=status.HTTP_201_CREATED)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    def put(self, request):
        """Reconfigures an existing bot, creating a new StrategyVersion (e.g. v2, v3)."""
        from apps.strategies.serializers import BotCreateSerializer
        strategy_id = request.data.get("id") or request.data.get("strategy_id")
        strategy = Strategy.objects.filter(id=strategy_id).first()
        if not strategy:
            return Response({"error": "Bot / Strategy not found"}, status=status.HTTP_404_NOT_FOUND)

        serializer = BotCreateSerializer(data=request.data, context={"strategy": strategy})
        if serializer.is_valid():
            updated = serializer.reconfigure(strategy, serializer.validated_data)
            return Response(StrategySerializer(updated).data, status=status.HTTP_200_OK)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    def patch(self, request):
        strategy_id = request.data.get("id")
        strategy = Strategy.objects.filter(id=strategy_id).first()
        if not strategy:
            return Response({"error": "Strategy not found"}, status=404)

        if "is_active" in request.data:
            strategy.is_active = bool(request.data["is_active"])
        if "family" in request.data:
            strategy.family = str(request.data["family"])
        if "decision_offset_minutes" in request.data:
            strategy.decision_offset_minutes = int(request.data["decision_offset_minutes"])

        strategy.save()
        return Response(StrategySerializer(strategy).data)

    def delete(self, request):
        """Deletes a bot/strategy ONLY if it is not allocated in any portfolio."""
        from apps.portfolios.models import Allocation
        strategy_id = request.data.get("id") or request.query_params.get("id")
        if not strategy_id:
            return Response({"error": "Parámetro 'id' es requerido para eliminar."}, status=status.HTTP_400_BAD_REQUEST)

        strategy = Strategy.objects.filter(id=strategy_id).first()
        if not strategy:
            return Response({"error": "Bot no encontrado."}, status=status.HTTP_404_NOT_FOUND)

        # Check if allocated in any active portfolio with target_weight > 0
        active_allocs = Allocation.objects.filter(strategy=strategy, target_weight__gt=0).select_related("portfolio")
        if active_allocs.exists():
            port_names = sorted(list(set(a.portfolio.name for a in active_allocs)))
            return Response({
                "error": f"No se puede eliminar el bot '{strategy.name}' porque está asignado activamente en los siguientes portafolios: {', '.join(port_names)}. Modifica la asignación en esos portafolios a 0% antes de eliminarlo."
            }, status=status.HTTP_400_BAD_REQUEST)

        # Remove zero-weight allocation records if any exist
        Allocation.objects.filter(strategy=strategy).delete()

        strat_name = strategy.name
        strategy.delete()

        return Response({
            "success": True,
            "message": f"Bot '{strat_name}' eliminado exitosamente."
        }, status=status.HTTP_200_OK)


class OpsStrategyCatalogView(APIView):
    """Bloqueo / desbloqueo de estrategias del catálogo para el armado de bots (el backtest no se ve afectado)."""
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        from apps.strategies.catalog_settings import strategies_catalog_with_availability
        return Response(strategies_catalog_with_availability())

    def patch(self, request):
        from apps.strategies.models import StrategyCatalogSetting
        from apps.strategies.catalog_settings import strategies_catalog_with_availability

        name = request.data.get("strategy_name")
        catalog = strategies_catalog_with_availability()
        if name not in catalog:
            return Response({"error": f"Estrategia '{name}' no existe en el catálogo."}, status=status.HTTP_404_NOT_FOUND)
        if catalog[name]["locked"]:
            return Response({"error": catalog[name]["blocked_reason"]}, status=status.HTTP_400_BAD_REQUEST)

        setting, _ = StrategyCatalogSetting.objects.get_or_create(strategy_name=name)
        if "available_for_bots" in request.data:
            setting.available_for_bots = bool(request.data["available_for_bots"])
        if "note" in request.data:
            setting.note = str(request.data["note"] or "")[:255]
        setting.updated_by = request.user
        setting.save()
        return Response(strategies_catalog_with_availability()[name])


def _parse_admin_bundle_allocations(raw_allocs):
    """Valida y normaliza la lista [{strategy, target_weight}] de un Motor Inteligente."""
    from decimal import InvalidOperation

    if not isinstance(raw_allocs, list):
        raise ValueError("El campo 'allocations' debe ser una lista de {strategy, target_weight}.")
    parsed = {}
    for item in raw_allocs:
        try:
            sid = int(item.get("strategy"))
            w = Decimal(str(item.get("target_weight", 0))).quantize(Decimal("0.0001"))
        except (TypeError, ValueError, InvalidOperation):
            raise ValueError(f"Asignación inválida: {item!r}")
        if w < 0 or w > 1:
            raise ValueError(f"El peso del bot {sid} debe estar entre 0% y 100%.")
        if w > 0:
            parsed[sid] = w
    if parsed:
        valid_ids = set(
            Strategy.objects.filter(id__in=parsed.keys()).exclude(kind="cash_sweep").values_list("id", flat=True)
        )
        missing = set(parsed.keys()) - valid_ids
        if missing:
            raise ValueError(f"Bots inexistentes o inválidos: {sorted(missing)}")
    total = sum(parsed.values(), Decimal("0"))
    if total > Decimal("1.0001"):
        raise ValueError(f"La suma de pesos internos del Motor no puede superar 100% (recibido {total * 100:.2f}%).")
    return parsed, total


class OpsBundlesView(APIView):
    """CRUD listado y creación de Motores Inteligentes (StrategyBundle / RecommendedPortfolio)."""
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        bundles = RecommendedPortfolio.objects.all().prefetch_related("allocations__strategy")
        return Response(AdminBundleSerializer(bundles, many=True).data)

    def post(self, request):
        data = dict(request.data)
        raw_allocs = data.pop("allocations", None)
        if not data.get("slug") and data.get("name"):
            data["slug"] = slugify(str(data["name"]))[:64]

        parsed_allocs = None
        if raw_allocs is not None:
            try:
                parsed_allocs, total_w = _parse_admin_bundle_allocations(raw_allocs)
            except ValueError as e:
                return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
            if data.get("is_published") and not parsed_allocs:
                return Response(
                    {"error": "No puedes publicar un Motor Inteligente sin al menos un bot asignado."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
        elif data.get("is_published"):
            return Response(
                {"error": "No puedes publicar un Motor Inteligente sin al menos un bot asignado."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        serializer = AdminBundleSerializer(data=data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        with transaction.atomic():
            bundle = serializer.save(updated_by=request.user)
            if parsed_allocs:
                for sid, w in parsed_allocs.items():
                    RecommendedAllocation.objects.create(recommended=bundle, strategy_id=sid, target_weight=w)

        bundle = RecommendedPortfolio.objects.prefetch_related("allocations__strategy").get(pk=bundle.pk)
        return Response(AdminBundleSerializer(bundle).data, status=status.HTTP_201_CREATED)


class OpsBundleDetailView(APIView):
    """Detalle, edición (con versionado automático al cambiar bots/pesos) y borrado seguro."""
    permission_classes = [permissions.IsAdminUser]

    def _get_bundle(self, pk):
        return RecommendedPortfolio.objects.prefetch_related("allocations__strategy").filter(pk=pk).first()

    def get(self, request, pk):
        bundle = self._get_bundle(pk)
        if not bundle:
            return Response({"error": "Motor Inteligente no encontrado."}, status=status.HTTP_404_NOT_FOUND)
        return Response(AdminBundleSerializer(bundle).data)

    def put(self, request, pk):
        return self._update(request, pk, partial=False)

    def patch(self, request, pk):
        return self._update(request, pk, partial=True)

    def _update(self, request, pk, partial=True):
        bundle = self._get_bundle(pk)
        if not bundle:
            return Response({"error": "Motor Inteligente no encontrado."}, status=status.HTTP_404_NOT_FOUND)

        data = dict(request.data)
        raw_allocs = data.pop("allocations", None)
        parsed_allocs = None
        if raw_allocs is not None:
            try:
                parsed_allocs, _ = _parse_admin_bundle_allocations(raw_allocs)
            except ValueError as e:
                return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)

        will_be_published = data.get("is_published", bundle.is_published)
        effective_has_allocs = (
            bool(parsed_allocs) if parsed_allocs is not None else bundle.allocations.exists()
        )
        if will_be_published and not effective_has_allocs:
            return Response(
                {"error": "No puedes publicar un Motor Inteligente sin al menos un bot asignado."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        serializer = AdminBundleSerializer(bundle, data=data, partial=partial)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        with transaction.atomic():
            bundle = serializer.save(updated_by=request.user)
            if parsed_allocs is not None:
                old_map = {a.strategy_id: a.target_weight for a in bundle.allocations.all()}
                if old_map != parsed_allocs:
                    bundle.allocations.all().delete()
                    for sid, w in parsed_allocs.items():
                        RecommendedAllocation.objects.create(recommended=bundle, strategy_id=sid, target_weight=w)
                    bundle.version += 1
                    bundle.save(update_fields=["version", "updated_at"])

        bundle = self._get_bundle(pk)
        return Response(AdminBundleSerializer(bundle).data)

    def delete(self, request, pk):
        bundle = self._get_bundle(pk)
        if not bundle:
            return Response({"error": "Motor Inteligente no encontrado."}, status=status.HTTP_404_NOT_FOUND)
        active_links = PortfolioBundleAllocation.objects.filter(
            bundle=bundle,
            portfolio__status="active",
        ).filter(target_weight__gt=0, enabled=True).select_related("portfolio")
        if active_links.exists():
            names = sorted(set(l.portfolio.name for l in active_links))
            return Response(
                {
                    "error": (
                        f"No se puede eliminar '{bundle.name}' porque tiene portafolios activos asignados "
                        f"({', '.join(names[:5])}). Despublícalo para dejar de ofrecerlo a nuevos clientes."
                    )
                },
                status=status.HTTP_400_BAD_REQUEST,
            )
        name = bundle.name
        bundle.delete()
        return Response({"success": True, "message": f"Motor Inteligente '{name}' eliminado."})


class OpsBundlePropagateView(APIView):
    """Vista previa (dry_run=true) y propagación controlada de cambios del Motor a clientes suscritos."""
    permission_classes = [permissions.IsAdminUser]

    def post(self, request, pk):
        from apps.portfolios.bundles import BundleError, propagate_bundle_to_portfolios

        bundle = RecommendedPortfolio.objects.filter(pk=pk).first()
        if not bundle:
            return Response({"error": "Motor Inteligente no encontrado."}, status=status.HTTP_404_NOT_FOUND)
        apply_at = request.data.get("apply_at") or "next_rebalance"
        dry_run = bool(request.data.get("dry_run", False))
        try:
            res = propagate_bundle_to_portfolios(bundle, apply_at=apply_at, dry_run=dry_run)
        except BundleError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        return Response(res)


class OpsBundleBacktestPreviewView(APIView):
    """Calcula CAGR 1Y, CAGR 5Y, Max Drawdown y Sharpe combinados de los bots de un Motor Inteligente."""
    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        from apps.portfolios.bundles import BundleError, compute_bundle_backtest_metrics

        bundle_id = request.data.get("bundle_id")
        raw_allocs = request.data.get("allocations")
        years = int(request.data.get("years", 5) or 5)
        end_date = request.data.get("end_date") or None
        proxy_vol_mult = float(request.data.get("proxy_vol_mult", 1.5) or 1.5)

        pairs = []
        if raw_allocs is not None:
            try:
                parsed, _ = _parse_admin_bundle_allocations(raw_allocs)
            except ValueError as e:
                return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
            strats = {s.id: s for s in Strategy.objects.filter(id__in=parsed.keys())}
            pairs = [(strats[sid], w) for sid, w in parsed.items() if sid in strats]
        elif bundle_id:
            bundle = RecommendedPortfolio.objects.prefetch_related("allocations__strategy").filter(pk=bundle_id).first()
            if not bundle:
                return Response({"error": "Motor Inteligente no encontrado."}, status=status.HTTP_404_NOT_FOUND)
            pairs = [(a.strategy, a.target_weight) for a in bundle.allocations.all()]
        else:
            return Response(
                {"error": "Debes enviar 'allocations' o 'bundle_id'."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            metrics = compute_bundle_backtest_metrics(
                pairs, years=years, end_date=end_date, proxy_vol_mult=proxy_vol_mult
            )
        except (BundleError, ValueError) as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            return Response({"error": f"Error calculando backtest combinado: {e}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        return Response(metrics)


class OpsClientConfigView(APIView):
    """Configuración por defecto (rebalanceo y Cash Sweep) para portafolios de clientes."""
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        cfg = ClientPlatformConfig.get_solo()
        return Response(ClientPlatformConfigSerializer(cfg).data)

    def put(self, request):
        return self._update(request, partial=False)

    def patch(self, request):
        return self._update(request, partial=True)

    def _update(self, request, partial=True):
        cfg = ClientPlatformConfig.get_solo()
        serializer = ClientPlatformConfigSerializer(cfg, data=request.data, partial=partial)
        if serializer.is_valid():
            serializer.save(updated_by=request.user)
            return Response(serializer.data)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


# Compatibilidad con ruta legacy /api/v1/ops/recommended-portfolios/
OpsRecommendedPortfoliosView = OpsBundlesView


from django.utils import timezone


class OpsBacktestView(APIView):
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        runs = BacktestRun.objects.all().order_by("-created_at")[:20]
        return Response(BacktestRunSerializer(runs, many=True).data)

    def post(self, request):
        strategy_id = request.data.get("strategy_id")
        strat_slug = request.data.get("strategy_slug")
        bot_type = request.data.get("bot_type")
        traded_symbol = request.data.get("traded_symbol")
        signal_symbol = request.data.get("signal_symbol")
        strategies_config = request.data.get("strategies")

        strat = None
        if strategy_id:
            strat = Strategy.objects.filter(id=strategy_id).first()
        elif strat_slug:
            strat = Strategy.objects.filter(slug=strat_slug).first()

        today_str = timezone.now().strftime("%Y-%m-%d")
        default_start = (timezone.now() - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
        raw_start = request.data.get("start_date")
        full_history = bool(request.data.get("full_history", False)) or (
            isinstance(raw_start, str) and raw_start.strip().lower() in ("max", "all")
        )
        start_date = "max" if full_history else str(raw_start or default_start)
        end_date = str(request.data.get("end_date") or today_str)
        initial_capital = float(request.data.get("initial_capital", 100000.0))
        periodic_deposit = float(request.data.get("periodic_deposit", 0.0) or 0.0)
        deposit_frequency = str(request.data.get("deposit_frequency", "monthly") or "monthly")
        base_leverage = float(request.data.get("leverage") or request.data.get("base_leverage") or 1.0)
        max_leverage = float(request.data.get("max_leverage") or base_leverage)
        use_dynamic_leverage = bool(request.data.get("use_dynamic_leverage", request.data.get("use_regimes", False)))
        # Sin flag explicito, un bot guardado usa la politica de su version (fixed / regime_pf)
        explicit_dynamic = "use_dynamic_leverage" in request.data or "use_regimes" in request.data
        leverage_policy = request.data.get("leverage_policy") or None

        v = (strat.versions.filter(status="live").first() or strat.versions.order_by("-version").first()) if strat else None

        effective_traded_sym = (traded_symbol or "").strip().upper()
        if not effective_traded_sym and v:
            traded_inst = v.instruments.filter(role="traded").first()
            effective_traded_sym = traded_inst.instrument.symbol if traded_inst else "QQQ"
        if not effective_traded_sym:
            effective_traded_sym = "QQQ"

        slug_label = strat.slug if strat else f"adhoc-{effective_traded_sym.lower()}"

        run = BacktestRun.objects.create(
            version=v,
            strategy_slug=slug_label,
            instruments=[effective_traded_sym],
            start_date="1900-01-01" if full_history else start_date,
            end_date=end_date,
            initial_capital=Decimal(str(initial_capital)),
            status="running",
        )

        try:
            engine = BacktestEngine(initial_cash=initial_capital)

            if strategies_config or traded_symbol or not strat:
                res = engine.run_for_config(
                    bot_type=bot_type or (strat.kind if strat else "one_strategy"),
                    traded_symbol=effective_traded_sym,
                    signal_symbol=signal_symbol,
                    strategies=strategies_config or [],
                    start_date=start_date,
                    end_date=end_date,
                    leverage=base_leverage,
                    max_leverage=max_leverage,
                    use_dynamic_leverage=use_dynamic_leverage,
                    periodic_deposit=periodic_deposit,
                    deposit_frequency=deposit_frequency,
                    leverage_policy=leverage_policy,
                )
            else:
                res = engine.run_for_strategy(
                    strat,
                    start_date=start_date,
                    end_date=end_date,
                    leverage=base_leverage,
                    max_leverage=max_leverage,
                    use_dynamic_leverage=use_dynamic_leverage if explicit_dynamic else None,
                    leverage_policy=leverage_policy,
                    periodic_deposit=periodic_deposit,
                    deposit_frequency=deposit_frequency,
                )

            if res.get("start_date"):
                run.start_date = res["start_date"]
            if res.get("end_date"):
                run.end_date = res["end_date"]
            run.status = "done"
            run.metrics = {
                "roi_pct": res["roi_pct"],
                "cagr_pct": res["cagr_pct"],
                "max_drawdown_pct": res["max_drawdown_pct"],
                "sharpe_ratio": res["sharpe_ratio"],
                "sortino_ratio": res["sortino_ratio"],
                "win_rate_pct": res["win_rate_pct"],
                "profit_factor": res["profit_factor"],
                "total_trades": res["total_trades"],
                "final_value": res["final_value"],
                "benchmark_final_value": res["benchmark_final_value"],
                "benchmark_roi_pct": res["benchmark_roi_pct"],
                "benchmark_cagr_pct": res["benchmark_cagr_pct"],
                "benchmark_max_drawdown_pct": res["benchmark_max_drawdown_pct"],
                "alpha_vs_benchmark": res["alpha_vs_benchmark"],
                "total_invested": res.get("total_invested", initial_capital),
                "periodic_deposit": res.get("periodic_deposit", 0.0),
                "deposit_frequency": res.get("deposit_frequency", "monthly"),
                "deposits_count": res.get("deposits_count", 0),
                "accumulated_shares": res.get("accumulated_shares", 0.0),
                "cash_remaining": res.get("cash_remaining", 0.0),
                "trades": res.get("trades", []),
                "trade_markers": res.get("trade_markers", []),
                "applied_leverage": res.get("applied_leverage", {}),
                **({
                    "margin_calls": res["margin_calls"],
                    "margin_interest_paid": res["margin_interest_paid"],
                    "resizes": res["resizes"],
                } if "margin_calls" in res else {}),
            }
            run.equity_curve = res["equity_curve"]
            run.save()

            data = BacktestRunSerializer(run).data
            data["trades"] = res.get("trades", [])
            data["trade_markers"] = res.get("trade_markers", [])
            data["applied_leverage"] = res.get("applied_leverage", {})
            if "margin_calls" in res:
                data["margin_calls"] = res["margin_calls"]
                data["margin_interest_paid"] = res["margin_interest_paid"]
                data["resizes"] = res["resizes"]
            data["symbol"] = res.get("symbol", effective_traded_sym)
            data["bot_type"] = res.get("bot_type", bot_type)
            data["total_invested"] = res.get("total_invested", initial_capital)
            data["periodic_deposit"] = res.get("periodic_deposit", 0.0)
            data["deposit_frequency"] = res.get("deposit_frequency", "monthly")
            data["accumulated_shares"] = res.get("accumulated_shares", 0.0)
            data["cash_remaining"] = res.get("cash_remaining", 0.0)
            return Response(data, status=status.HTTP_201_CREATED)
        except Exception as e:
            run.status = "failed"
            run.error_message = str(e)
            run.save()
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)


class OpsKillSwitchView(APIView):
    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        reason = request.data.get("reason", "Operator emergency trigger")
        ks = KillSwitch.objects.create(
            reason=reason,
            is_active=True,
        )
        # Immediately disable trading on all portfolios if system-wide
        Portfolio.objects.all().update(trading_enabled=False)
        return Response({
            "message": "Emergency Kill Switch activated. All trading disabled.",
            "kill_switch_id": ks.id,
            "reason": reason,
        })
