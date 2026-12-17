import logging
from decimal import Decimal, InvalidOperation
from django.conf import settings
from django.db import transaction
from django.shortcuts import get_object_or_404
from django.utils.text import slugify
from rest_framework import status
from rest_framework.permissions import IsAdminUser, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.crypto_perps.binance_client import BinanceFuturesClient
from apps.crypto_perps.bundles import (
    CRYPTO_BUNDLE_TECHNICAL_FIELDS,
    CryptoBundleError,
    create_client_crypto_portfolio,
    propagate_crypto_bundle_to_portfolios,
)
from apps.crypto_perps.engine import (
    pause_and_flatten_portfolio,
    reconcile_portfolio_state,
    run_8h_preclose_cycle_for_portfolio,
)
from apps.crypto_perps.marketdata import (
    refresh_all_mark_prices,
    seed_recommended_universe,
    sync_all_active_symbols_8h,
    validate_and_sync_symbol,
)
from apps.crypto_perps.models import (
    CryptoBundle,
    CryptoCredential,
    CryptoExchangeSymbol,
    CryptoPortfolio,
    CryptoPortfolioSymbol,
)
from apps.crypto_perps.serializers import (
    AdminCryptoBundleSerializer,
    ClientCryptoBundleCatalogSerializer,
    ClientCryptoPortfolioDetailSerializer,
    ClientCryptoPortfolioListSerializer,
    CryptoCredentialSerializer,
    CryptoExchangeSymbolSerializer,
    CryptoPortfolioDetailSerializer,
    CryptoPortfolioListSerializer,
    CryptoPortfolioSymbolSerializer,
)

logger = logging.getLogger(__name__)


class StaffCryptoView(APIView):
    """Base view restricting all Crypto 24/7 endpoints to authenticated staff users."""
    permission_classes = [IsAuthenticated, IsAdminUser]


class CryptoSymbolListView(StaffCryptoView):
    def get(self, request):
        qs = CryptoExchangeSymbol.objects.all()
        return Response({
            "crypto_engine_enabled": bool(getattr(settings, "CRYPTO_ENGINE_ENABLED", False)),
            "symbols": CryptoExchangeSymbolSerializer(qs, many=True).data,
        })


class CryptoSymbolAddView(StaffCryptoView):
    """Validates any Binance USD-M USDT perpetual ticker, caches filters, and downloads 450 8h warmup bars."""
    def post(self, request):
        raw_symbol = (request.data.get("symbol") or "").strip().upper()
        tier = (request.data.get("tier") or "Custom").strip()
        sync_warmup = bool(request.data.get("sync_warmup", True))
        if not raw_symbol:
            return Response({"error": "Debes especificar un símbolo (ej. NEARUSDT)."}, status=status.HTTP_400_BAD_REQUEST)
        if not raw_symbol.endswith("USDT"):
            raw_symbol = f"{raw_symbol}USDT"

        try:
            ex_sym, meta = validate_and_sync_symbol(raw_symbol, tier=tier, sync_warmup=sync_warmup)
            return Response(
                {
                    "symbol": CryptoExchangeSymbolSerializer(ex_sym).data,
                    "warnings": meta.get("warnings", []),
                    "warmup_bars": meta.get("warmup_bars", 0),
                },
                status=status.HTTP_201_CREATED,
            )
        except ValueError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            logger.exception(f"Error adding Binance symbol {raw_symbol}: {e}")
            return Response({"error": f"Error consultando Binance fapi: {e}"}, status=status.HTTP_502_BAD_GATEWAY)


class CryptoSymbolSeedRecommendedView(StaffCryptoView):
    def post(self, request):
        sync_warmup = bool(request.data.get("sync_warmup", True))
        try:
            seeded = seed_recommended_universe(sync_warmup=sync_warmup)
            return Response({
                "seeded_count": len(seeded),
                "symbols": CryptoExchangeSymbolSerializer(seeded, many=True).data,
            })
        except Exception as e:
            logger.exception(f"Error seeding recommended crypto universe: {e}")
            return Response({"error": str(e)}, status=status.HTTP_502_BAD_GATEWAY)


class CryptoCredentialListCreateView(StaffCryptoView):
    def get(self, request):
        creds = CryptoCredential.objects.filter(user=request.user).order_by("-created_at")
        return Response(CryptoCredentialSerializer(creds, many=True).data)

    def post(self, request):
        label = (request.data.get("label") or "Binance USD-M Futures").strip()
        environment = (request.data.get("environment") or "testnet").strip()
        api_key = (request.data.get("api_key") or "").strip()
        api_secret = (request.data.get("api_secret") or "").strip()
        skip_test = bool(request.data.get("skip_test", False))

        if environment not in ("testnet", "live"):
            return Response({"error": "environment debe ser 'testnet' o 'live'."}, status=status.HTTP_400_BAD_REQUEST)
        if not api_key or not api_secret:
            return Response({"error": "api_key y api_secret son obligatorios."}, status=status.HTTP_400_BAD_REQUEST)

        ping = {"ok": True, "skipped": True}
        if not skip_test:
            client = BinanceFuturesClient(api_key=api_key, api_secret=api_secret, environment=environment)
            ping = client.test_connection()
            if not ping.get("ok"):
                return Response(
                    {"error": f"No se pudo conectar a Binance ({environment}): {ping.get('error')}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        cred = CryptoCredential(user=request.user, label=label, environment=environment)
        cred.set_secrets(api_key, api_secret)
        cred.save()
        return Response(
            {"credential": CryptoCredentialSerializer(cred).data, "connection_check": ping},
            status=status.HTTP_201_CREATED,
        )


class CryptoPortfolioListCreateView(StaffCryptoView):
    def get(self, request):
        qs = CryptoPortfolio.objects.filter(user=request.user).select_related("credential")
        return Response(CryptoPortfolioListSerializer(qs, many=True).data)

    def post(self, request):
        serializer = CryptoPortfolioListSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        env = serializer.validated_data.get("environment", "paper_live_data")
        cred = serializer.validated_data.get("credential")
        if env in ("testnet", "live"):
            if cred is None or cred.user_id != request.user.id:
                return Response(
                    {"error": f"Un portafolio '{env}' requiere una credencial Binance válida."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if cred.environment != env:
                return Response(
                    {"error": f"La credencial seleccionada es '{cred.environment}', no '{env}'."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        init_cap = serializer.validated_data.get("initial_capital_usdt", Decimal("1000"))
        portfolio = serializer.save(
            user=request.user,
            cash_balance_usdt=init_cap,
            equity_usdt=init_cap,
            peak_equity_usdt=init_cap,
        )

        # Attach requested symbols or all seeded recommended symbols
        requested_symbols = request.data.get("symbols")
        if isinstance(requested_symbols, list) and requested_symbols:
            for sym_str in requested_symbols:
                ex_sym = CryptoExchangeSymbol.objects.filter(symbol=str(sym_str).upper().strip()).first()
                if ex_sym:
                    CryptoPortfolioSymbol.objects.get_or_create(portfolio=portfolio, exchange_symbol=ex_sym)
        elif request.data.get("attach_recommended", True):
            for ex_sym in CryptoExchangeSymbol.objects.filter(is_recommended=True):
                CryptoPortfolioSymbol.objects.get_or_create(portfolio=portfolio, exchange_symbol=ex_sym)

        # For Testnet/Live portfolios, immediately pull real Binance Futures balance so initial capital & equity match
        if env in ("testnet", "live"):
            try:
                reconcile_portfolio_state(portfolio, repair_missing_sl=False)
                portfolio.refresh_from_db()
                if portfolio.equity_usdt > 0:
                    portfolio.initial_capital_usdt = portfolio.equity_usdt
                    portfolio.peak_equity_usdt = portfolio.equity_usdt
                    portfolio.save(update_fields=["initial_capital_usdt", "peak_equity_usdt", "updated_at"])
            except Exception as e:
                logger.warning(f"Initial Binance balance sync failed for new portfolio {portfolio.id}: {e}")

        return Response(CryptoPortfolioDetailSerializer(portfolio).data, status=status.HTTP_201_CREATED)


class CryptoPortfolioDetailView(StaffCryptoView):
    def _get_portfolio(self, request, pk):
        return get_object_or_404(
            CryptoPortfolio.objects.select_related("credential").prefetch_related("symbols__exchange_symbol"),
            pk=pk,
            user=request.user,
        )

    def get(self, request, pk):
        portfolio = self._get_portfolio(request, pk)
        return Response(CryptoPortfolioDetailSerializer(portfolio).data)

    def patch(self, request, pk):
        portfolio = self._get_portfolio(request, pk)
        serializer = CryptoPortfolioListSerializer(portfolio, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        portfolio.refresh_from_db()
        return Response(CryptoPortfolioDetailSerializer(portfolio).data)

    def delete(self, request, pk):
        portfolio = self._get_portfolio(request, pk)
        if portfolio.symbols.exclude(position=0).exists():
            return Response(
                {"error": "No se puede eliminar un portafolio con posiciones abiertas. Ejecuta Kill-Switch primero."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        portfolio.delete()
        return Response({"deleted": True}, status=status.HTTP_200_OK)


class CryptoPortfolioSymbolManageView(StaffCryptoView):
    """Add any Binance USDT perpetual to a portfolio or update its status (active / closing_only / disabled)."""

    def post(self, request, pk):
        portfolio = get_object_or_404(CryptoPortfolio, pk=pk, user=request.user)
        raw_symbol = (request.data.get("symbol") or "").strip().upper()
        new_status = (request.data.get("status") or "active").strip()
        if new_status not in ("active", "closing_only", "disabled"):
            return Response({"error": "status inválido."}, status=status.HTTP_400_BAD_REQUEST)
        if not raw_symbol:
            return Response({"error": "symbol es obligatorio."}, status=status.HTTP_400_BAD_REQUEST)
        if not raw_symbol.endswith("USDT"):
            raw_symbol = f"{raw_symbol}USDT"

        ex_sym = CryptoExchangeSymbol.objects.filter(symbol=raw_symbol).first()
        warnings = []
        if ex_sym is None:
            try:
                ex_sym, meta = validate_and_sync_symbol(raw_symbol, tier="Custom", sync_warmup=True)
                warnings = meta.get("warnings", [])
            except ValueError as e:
                return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
            except Exception as e:
                return Response({"error": f"Error validando símbolo en Binance: {e}"}, status=status.HTTP_502_BAD_GATEWAY)

        ps, created = CryptoPortfolioSymbol.objects.get_or_create(
            portfolio=portfolio,
            exchange_symbol=ex_sym,
            defaults={"status": new_status},
        )
        if not created:
            if new_status == "disabled" and ps.position != 0:
                return Response(
                    {"error": f"{raw_symbol} tiene posición abierta. Usa 'closing_only' para dejarlo cerrar por señal/SL."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            ps.status = new_status
            if request.data.get("reset_blocks"):
                ps.blocked_long_until_reset = False
                ps.blocked_short_until_reset = False
            ps.save()

        return Response(
            {
                "portfolio_symbol": CryptoPortfolioSymbolSerializer(ps).data,
                "warnings": warnings,
                "created": created,
            },
            status=status.HTTP_201_CREATED if created else status.HTTP_200_OK,
        )

    def delete(self, request, pk, symbol_id):
        portfolio = get_object_or_404(CryptoPortfolio, pk=pk, user=request.user)
        ps = get_object_or_404(CryptoPortfolioSymbol, pk=symbol_id, portfolio=portfolio)
        if ps.position != 0:
            return Response(
                {"error": "No se puede remover un par con posición abierta. Pásalo a 'closing_only'."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        ps.delete()
        return Response({"deleted": True, "symbol_id": symbol_id}, status=status.HTTP_200_OK)


class CryptoPortfolioSyncView(StaffCryptoView):
    def post(self, request, pk):
        portfolio = get_object_or_404(CryptoPortfolio, pk=pk, user=request.user)
        try:
            refresh_all_mark_prices([s.exchange_symbol.symbol for s in portfolio.symbols.select_related("exchange_symbol")])
            res = reconcile_portfolio_state(portfolio, repair_missing_sl=True)
            portfolio.refresh_from_db()
            return Response({"sync": res, "portfolio": CryptoPortfolioDetailSerializer(portfolio).data})
        except Exception as e:
            logger.exception(f"Manual sync failed for crypto portfolio {pk}: {e}")
            return Response({"error": str(e)}, status=status.HTTP_502_BAD_GATEWAY)


class CryptoPortfolioRunCycleView(StaffCryptoView):
    def post(self, request, pk):
        portfolio = get_object_or_404(CryptoPortfolio, pk=pk, user=request.user)
        force = bool(request.data.get("force", True))
        sync_market = bool(request.data.get("sync_market", True))
        try:
            if sync_market:
                sync_all_active_symbols_8h(include_forming=True)
                refresh_all_mark_prices()
            run = run_8h_preclose_cycle_for_portfolio(portfolio, force=force)
            portfolio.refresh_from_db()
            return Response({
                "cycle_status": run.status,
                "actions": run.actions_summary,
                "errors": run.errors,
                "portfolio": CryptoPortfolioDetailSerializer(portfolio).data,
            })
        except Exception as e:
            logger.exception(f"Manual 8h cycle failed for crypto portfolio {pk}: {e}")
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class CryptoPortfolioKillSwitchView(StaffCryptoView):
    def post(self, request, pk):
        portfolio = get_object_or_404(CryptoPortfolio, pk=pk, user=request.user)
        try:
            res = pause_and_flatten_portfolio(portfolio)
            portfolio.refresh_from_db()
            return Response({"kill_switch": res, "portfolio": CryptoPortfolioDetailSerializer(portfolio).data})
        except Exception as e:
            logger.exception(f"Kill-switch failed for crypto portfolio {pk}: {e}")
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ==============================================================================
# Fase 2: Admin Ops Views for CryptoBundle (/api/v1/ops/crypto-bundles/)
# ==============================================================================


def _resolve_bundle_symbols_input(data: dict):
    """
    Normalizes either `symbol_ids` (list of ints) or `symbols` (list of ints or ticker strings)
    into a list of `CryptoExchangeSymbol` instances, or returns None if neither key was provided.
    """
    raw = None
    if "symbol_ids" in data:
        raw = data.pop("symbol_ids")
    elif "symbols" in data:
        raw = data.pop("symbols")
    else:
        return None

    if not isinstance(raw, list):
        raise ValueError("La lista de símbolos debe enviarse como un arreglo.")

    resolved = []
    seen = set()
    for item in raw:
        ex_sym = None
        if isinstance(item, int) or (isinstance(item, str) and item.isdigit()):
            ex_sym = CryptoExchangeSymbol.objects.filter(pk=int(item)).first()
        elif isinstance(item, str):
            code = item.strip().upper()
            if code and not code.endswith("USDT"):
                code = f"{code}USDT"
            ex_sym = CryptoExchangeSymbol.objects.filter(symbol=code).first()
        if ex_sym is None:
            raise ValueError(f"Símbolo perpetuo no encontrado en el catálogo: {item!r}")
        if ex_sym.id not in seen:
            seen.add(ex_sym.id)
            resolved.append(ex_sym)
    return resolved


def _build_unique_crypto_bundle_slug(raw_name_or_slug: str, exclude_pk=None) -> str:
    base = slugify(str(raw_name_or_slug or "motor-crypto"))[:56] or "motor-crypto"
    candidate = base
    idx = 2
    qs = CryptoBundle.objects.all()
    if exclude_pk:
        qs = qs.exclude(pk=exclude_pk)
    while qs.filter(slug=candidate).exists():
        candidate = f"{base}-{idx}"
        idx += 1
    return candidate


class OpsCryptoBundlesView(StaffCryptoView):
    """CRUD listado y creación de Motores Inteligentes Crypto (Staff only)."""

    def get(self, request):
        bundles = CryptoBundle.objects.all().prefetch_related("symbols", "portfolios")
        return Response(AdminCryptoBundleSerializer(bundles, many=True).data)

    def post(self, request):
        data = dict(request.data)
        try:
            resolved_symbols = _resolve_bundle_symbols_input(data)
        except ValueError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)

        if not data.get("slug") and data.get("name"):
            data["slug"] = _build_unique_crypto_bundle_slug(data["name"])

        if data.get("is_published") and not resolved_symbols:
            return Response(
                {"error": "No puedes publicar un Motor Inteligente Crypto sin al menos un par perpetuo activo."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        serializer = AdminCryptoBundleSerializer(data=data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        with transaction.atomic():
            bundle = serializer.save(updated_by=request.user)
            if resolved_symbols is not None:
                bundle.symbols.set(resolved_symbols)

        bundle = CryptoBundle.objects.prefetch_related("symbols", "portfolios").get(pk=bundle.pk)
        return Response(AdminCryptoBundleSerializer(bundle).data, status=status.HTTP_201_CREATED)


class OpsCryptoBundleDetailView(StaffCryptoView):
    """Detalle, edición (con auto-incremento de version al cambiar parámetros/símbolos) y borrado seguro."""

    def _get_bundle(self, pk):
        return CryptoBundle.objects.prefetch_related("symbols", "portfolios").filter(pk=pk).first()

    def get(self, request, pk):
        bundle = self._get_bundle(pk)
        if not bundle:
            return Response({"error": "Motor Inteligente Crypto no encontrado."}, status=status.HTTP_404_NOT_FOUND)
        return Response(AdminCryptoBundleSerializer(bundle).data)

    def put(self, request, pk):
        return self._update(request, pk, partial=False)

    def patch(self, request, pk):
        return self._update(request, pk, partial=True)

    def _update(self, request, pk, partial=True):
        bundle = self._get_bundle(pk)
        if not bundle:
            return Response({"error": "Motor Inteligente Crypto no encontrado."}, status=status.HTTP_404_NOT_FOUND)

        data = dict(request.data)
        try:
            resolved_symbols = _resolve_bundle_symbols_input(data)
        except ValueError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)

        will_be_published = data.get("is_published", bundle.is_published)
        effective_has_symbols = (
            bool(resolved_symbols) if resolved_symbols is not None else bundle.symbols.exists()
        )
        if will_be_published and not effective_has_symbols:
            return Response(
                {"error": "No puedes publicar un Motor Inteligente Crypto sin al menos un par perpetuo activo."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        old_tech = {
            f: (dict(getattr(bundle, f)) if isinstance(getattr(bundle, f), dict) else getattr(bundle, f))
            for f in CRYPTO_BUNDLE_TECHNICAL_FIELDS
        }
        old_sym_ids = set(bundle.symbols.values_list("id", flat=True))

        serializer = AdminCryptoBundleSerializer(bundle, data=data, partial=partial)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        with transaction.atomic():
            bundle = serializer.save(updated_by=request.user)
            if resolved_symbols is not None:
                bundle.symbols.set(resolved_symbols)

            new_tech = {f: getattr(bundle, f) for f in CRYPTO_BUNDLE_TECHNICAL_FIELDS}
            new_sym_ids = set(bundle.symbols.values_list("id", flat=True))
            if old_tech != new_tech or old_sym_ids != new_sym_ids:
                bundle.version += 1
                bundle.save(update_fields=["version", "updated_at"])

        bundle = self._get_bundle(pk)
        return Response(AdminCryptoBundleSerializer(bundle).data)

    def delete(self, request, pk):
        bundle = self._get_bundle(pk)
        if not bundle:
            return Response({"error": "Motor Inteligente Crypto no encontrado."}, status=status.HTTP_404_NOT_FOUND)
        linked = bundle.portfolios.all()
        if linked.exists():
            names = sorted(set(p.name for p in linked[:5]))
            return Response(
                {
                    "error": (
                        f"No se puede eliminar '{bundle.name}' porque tiene portafolios asociados "
                        f"({', '.join(names)}). Despublícalo para dejar de ofrecerlo a nuevos clientes."
                    )
                },
                status=status.HTTP_400_BAD_REQUEST,
            )
        name = bundle.name
        bundle.delete()
        return Response({"deleted": True, "message": f"Motor Inteligente Crypto '{name}' eliminado."})


class OpsCryptoBundlePropagateView(StaffCryptoView):
    """Vista previa (dry_run=true) y propagación controlada de parámetros y rotación de pares a clientes."""

    def post(self, request, pk):
        bundle = CryptoBundle.objects.prefetch_related("symbols").filter(pk=pk).first()
        if not bundle:
            return Response({"error": "Motor Inteligente Crypto no encontrado."}, status=status.HTTP_404_NOT_FOUND)
        dry_run = bool(request.data.get("dry_run", False))
        removed_action = (request.data.get("removed_positions_action") or "closing_only").strip()
        try:
            res = propagate_crypto_bundle_to_portfolios(
                bundle,
                dry_run=dry_run,
                removed_positions_action=removed_action,
            )
        except CryptoBundleError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        return Response(res)


# ==============================================================================
# Fase 2: Client Black-Box Views (/api/v1/crypto/bundles/ & /api/v1/crypto/client/*)
# ==============================================================================


class ClientCryptoBundleCatalogView(APIView):
    """Catálogo Caja Negra de Motores Inteligentes Crypto publicados para clientes."""
    permission_classes = [IsAuthenticated]

    def get(self, request):
        bundles = (
            CryptoBundle.objects.filter(is_active=True, is_published=True)
            .prefetch_related("nav_history")
            .order_by("display_order", "name")
        )
        return Response(ClientCryptoBundleCatalogSerializer(bundles, many=True).data)


class ClientCryptoExchangeCatalogView(APIView):
    """Lista de exchanges de futuros perpetuos disponibles y próximos para clientes."""
    permission_classes = [IsAuthenticated]

    def get(self, request):
        return Response([
            {
                "provider": "binance_futures",
                "name": "Binance USD-M Futures",
                "status": "available",
                "description": "Ejecución automática 24/7 vía API sobre perpetuos USDT en tu propia cuenta Binance.",
            },
            {
                "provider": "bybit",
                "name": "Bybit Perpetuals",
                "status": "coming_soon",
                "description": "Conexión directa con futuros perpetuos USDT en Bybit (Próximamente).",
            },
            {
                "provider": "okx",
                "name": "OKX Futures",
                "status": "coming_soon",
                "description": "Ejecución automática sobre perpetuos USDT en OKX (Próximamente).",
            },
        ])


class ClientCryptoCredentialTestView(APIView):
    """Verifica conexión de API Key y Secret contra Binance USD-M Futures Live sin guardar."""
    permission_classes = [IsAuthenticated]

    def post(self, request):
        api_key = (request.data.get("api_key") or "").strip()
        api_secret = (request.data.get("api_secret") or "").strip()
        if not api_key or not api_secret:
            return Response({"error": "Debes ingresar API Key y API Secret."}, status=status.HTTP_400_BAD_REQUEST)

        client = BinanceFuturesClient(api_key=api_key, api_secret=api_secret, environment="live")
        ping = client.test_connection()
        if not ping.get("ok"):
            return Response(
                {"error": f"No se pudo conectar con Binance USD-M Futures: {ping.get('error')}"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        return Response({"ok": True, "connection_check": ping})


class ClientCryptoCredentialListCreateView(APIView):
    """Gestión multi-tenant estricta (user=request.user) de credenciales Binance Futures Live del cliente."""
    permission_classes = [IsAuthenticated]

    def get(self, request):
        creds = [
            c
            for c in CryptoCredential.objects.filter(user=request.user, environment="live").order_by("-created_at")
            if not c.is_archived
        ]
        return Response(CryptoCredentialSerializer(creds, many=True).data)

    def post(self, request):
        label = (request.data.get("label") or "Binance USD-M Futures").strip()[:64]
        api_key = (request.data.get("api_key") or "").strip()
        api_secret = (request.data.get("api_secret") or "").strip()
        if not api_key or not api_secret:
            return Response({"error": "API Key y API Secret son obligatorios."}, status=status.HTTP_400_BAD_REQUEST)

        client = BinanceFuturesClient(api_key=api_key, api_secret=api_secret, environment="live")
        ping = client.test_connection()
        if not ping.get("ok"):
            return Response(
                {"error": f"No se pudo conectar con Binance USD-M Futures: {ping.get('error')}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        cred = CryptoCredential(user=request.user, label=label, environment="live")
        cred.set_secrets(api_key, api_secret)
        cred.save()
        return Response(
            {"credential": CryptoCredentialSerializer(cred).data, "connection_check": ping},
            status=status.HTTP_201_CREATED,
        )


class ClientCryptoCredentialDetailView(APIView):
    """Elimina/archiva de forma segura una credencial propia del cliente (user=request.user)."""
    permission_classes = [IsAuthenticated]

    def delete(self, request, pk):
        cred = get_object_or_404(CryptoCredential, pk=pk, user=request.user)
        linked_ports = list(cred.portfolios.all())
        for port in linked_ports:
            if port.symbols.exclude(position=0).exists():
                return Response(
                    {
                        "error": (
                            f"El portafolio '{port.name}' tiene posiciones abiertas. "
                            "Ejecuta primero el Kill Switch antes de desconectar tus llaves."
                        )
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )
        with transaction.atomic():
            for port in linked_ports:
                if port.trading_enabled:
                    port.trading_enabled = False
                    port.save(update_fields=["trading_enabled", "updated_at"])
            cred.archive()
        return Response({"deleted": True, "id": pk})


class ClientCryptoPortfolioListCreateView(APIView):
    """Listado y creación de portafolios Crypto 24/7 para clientes (100% caja negra, managed_bundle)."""
    permission_classes = [IsAuthenticated]

    CLIENT_ALLOWED_CREATE_KEYS = {
        "name",
        "environment",
        "bundle_id",
        "bundle",
        "initial_capital_usdt",
        "credential_id",
        "credential",
    }

    def get(self, request):
        qs = (
            CryptoPortfolio.objects.filter(user=request.user)
            .select_related("bundle", "credential")
            .prefetch_related("symbols__exchange_symbol")
            .order_by("-created_at")
        )
        return Response(ClientCryptoPortfolioListSerializer(qs, many=True).data)

    def post(self, request):
        forbidden = set(request.data.keys()) - self.CLIENT_ALLOWED_CREATE_KEYS
        if forbidden:
            return Response(
                {
                    "error": (
                        "En modo Motores Inteligentes no se permite configurar parámetros técnicos "
                        f"ni símbolos manuales ({', '.join(sorted(forbidden))})."
                    )
                },
                status=status.HTTP_403_FORBIDDEN,
            )

        raw_bundle_id = request.data.get("bundle_id") or request.data.get("bundle")
        if not raw_bundle_id:
            return Response({"error": "Debes seleccionar un Motor Inteligente Crypto."}, status=status.HTTP_400_BAD_REQUEST)
        try:
            bundle_id = int(raw_bundle_id)
        except (TypeError, ValueError):
            return Response({"error": "bundle_id inválido."}, status=status.HTTP_400_BAD_REQUEST)

        bundle = CryptoBundle.objects.prefetch_related("symbols").filter(pk=bundle_id).first()
        if not bundle or not bundle.is_active or (not bundle.is_published and not request.user.is_staff):
            return Response(
                {"error": "El Motor Inteligente seleccionado no existe o no está publicado."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        env = (request.data.get("environment") or "paper_live_data").strip()
        if env == "paper":
            env = "paper_live_data"

        try:
            init_cap = Decimal(str(request.data.get("initial_capital_usdt", "1000")))
        except (InvalidOperation, TypeError, ValueError):
            return Response({"error": "initial_capital_usdt inválido."}, status=status.HTTP_400_BAD_REQUEST)

        cred = None
        raw_cred_id = request.data.get("credential_id") or request.data.get("credential")
        if raw_cred_id:
            try:
                cred = CryptoCredential.objects.filter(pk=int(raw_cred_id), user=request.user).first()
            except (TypeError, ValueError):
                cred = None
            if cred is None:
                return Response({"error": "Credencial Binance no encontrada."}, status=status.HTTP_400_BAD_REQUEST)

        try:
            portfolio = create_client_crypto_portfolio(
                user=request.user,
                bundle=bundle,
                name=request.data.get("name") or "",
                environment=env,
                initial_capital_usdt=init_cap,
                credential=cred,
            )
        except CryptoBundleError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)

        return Response(ClientCryptoPortfolioDetailSerializer(portfolio).data, status=status.HTTP_201_CREATED)


class ClientCryptoPortfolioDetailView(APIView):
    """Detalle, Activar/Pausar (estrictamente bloqueado para campos técnicos) y borrado seguro del cliente."""
    permission_classes = [IsAuthenticated]

    CLIENT_EDITABLE_FIELDS = {"name", "trading_enabled"}

    def _get_portfolio(self, request, pk):
        return get_object_or_404(
            CryptoPortfolio.objects.select_related("bundle", "credential").prefetch_related("symbols__exchange_symbol"),
            pk=pk,
            user=request.user,
        )

    def get(self, request, pk):
        portfolio = self._get_portfolio(request, pk)
        return Response(ClientCryptoPortfolioDetailSerializer(portfolio).data)

    def patch(self, request, pk):
        portfolio = self._get_portfolio(request, pk)
        forbidden = set(request.data.keys()) - self.CLIENT_EDITABLE_FIELDS
        if forbidden:
            return Response(
                {
                    "error": (
                        "No tienes permisos para modificar parámetros técnicos del Motor Inteligente "
                        f"({', '.join(sorted(forbidden))})."
                    )
                },
                status=status.HTTP_403_FORBIDDEN,
            )

        update_fields = ["updated_at"]
        if "name" in request.data:
            new_name = str(request.data.get("name") or "").strip()
            if not new_name:
                return Response({"error": "El nombre del portafolio no puede estar vacío."}, status=status.HTTP_400_BAD_REQUEST)
            portfolio.name = new_name[:128]
            update_fields.append("name")

        if "trading_enabled" in request.data:
            next_enabled = bool(request.data.get("trading_enabled"))
            if next_enabled and portfolio.environment == "live":
                if not portfolio.credential or portfolio.credential.is_archived:
                    return Response(
                        {"error": "Debes tener una credencial de Binance USD-M Futures activa antes de activar el Motor."},
                        status=status.HTTP_400_BAD_REQUEST,
                    )
            portfolio.trading_enabled = next_enabled
            update_fields.append("trading_enabled")

        portfolio.save(update_fields=update_fields)
        portfolio.refresh_from_db()
        return Response(ClientCryptoPortfolioDetailSerializer(portfolio).data)

    def delete(self, request, pk):
        portfolio = self._get_portfolio(request, pk)
        if portfolio.symbols.exclude(position=0).exists():
            return Response(
                {"error": "No se puede eliminar un portafolio con posiciones abiertas. Ejecuta el Kill Switch primero."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        portfolio.delete()
        return Response({"deleted": True}, status=status.HTTP_200_OK)


class ClientCryptoPortfolioSyncView(APIView):
    """Sincroniza saldo USDT y posiciones reales con Binance Futures para el portafolio propio del cliente."""
    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        portfolio = get_object_or_404(CryptoPortfolio, pk=pk, user=request.user)
        try:
            refresh_all_mark_prices([s.exchange_symbol.symbol for s in portfolio.symbols.select_related("exchange_symbol")])
            res = reconcile_portfolio_state(portfolio, repair_missing_sl=True)
            portfolio.refresh_from_db()
            return Response({
                "sync": res,
                "portfolio": ClientCryptoPortfolioDetailSerializer(portfolio).data,
            })
        except Exception as e:
            logger.exception(f"Client manual sync failed for crypto portfolio {pk}: {e}")
            return Response({"error": str(e)}, status=status.HTTP_502_BAD_GATEWAY)


class ClientCryptoPortfolioKillSwitchView(APIView):
    """Kill Switch de emergencia del cliente: pausa operación y cierra posiciones abiertas a mercado."""
    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        portfolio = get_object_or_404(CryptoPortfolio, pk=pk, user=request.user)
        try:
            res = pause_and_flatten_portfolio(portfolio)
            portfolio.refresh_from_db()
            return Response({
                "kill_switch": res,
                "portfolio": ClientCryptoPortfolioDetailSerializer(portfolio).data,
            })
        except Exception as e:
            logger.exception(f"Client kill-switch failed for crypto portfolio {pk}: {e}")
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

