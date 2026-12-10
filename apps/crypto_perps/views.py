import logging
from decimal import Decimal
from django.conf import settings
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.permissions import IsAdminUser, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.crypto_perps.binance_client import BinanceFuturesClient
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
    CryptoCredential,
    CryptoExchangeSymbol,
    CryptoPortfolio,
    CryptoPortfolioSymbol,
)
from apps.crypto_perps.serializers import (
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
