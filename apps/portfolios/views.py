from rest_framework import viewsets, permissions, status
from rest_framework.decorators import action
from rest_framework.exceptions import PermissionDenied, ValidationError as DRFValidationError
from rest_framework.response import Response
from rest_framework.views import APIView
from django.shortcuts import get_object_or_404
from decimal import Decimal

from apps.portfolios.models import Portfolio, Allocation, AllocationChange, RecommendedPortfolio
from apps.portfolios.serializers import (
    AllocationChangeSerializer,
    AllocationSerializer,
    ClientBundleSerializer,
    PortfolioBundleAllocationSerializer,
    PortfolioSerializer,
    pending_changes_payload,
)
from apps.brokers.models import BrokerAccount
from apps.brokers.serializers import BrokerAccountSerializer
from apps.accounting.models import LogicalPosition
from apps.trading.models import Order
from apps.strategies.models import Strategy
from apps.strategies.serializers import StrategySerializer


def _jsonable(row: dict) -> dict:
    """Convierte Decimals a float redondeado para la respuesta JSON."""
    return {k: (float(round(v, 6)) if isinstance(v, Decimal) else v) for k, v in row.items()}


def _paginate(request, items, default_size=20, max_size=100):
    """Pagina `items` si la petición trae ?page=; sin ese parámetro devuelve la lista completa."""
    if "page" not in request.query_params:
        return None
    try:
        page = max(int(request.query_params.get("page", 1)), 1)
        size = min(max(int(request.query_params.get("page_size", default_size)), 1), max_size)
    except ValueError:
        page, size = 1, default_size
    start = (page - 1) * size
    return {"count": len(items), "page": page, "page_size": size, "items": items[start:start + size]}


class MeView(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        user = request.user
        plan = user.effective_plan
        live_count = Portfolio.objects.filter(user=user, kind="live").exclude(status="closed").count()
        paper_count = Portfolio.objects.filter(user=user, kind="paper").exclude(status="closed").count()

        from apps.crypto_perps.models import CryptoPortfolio
        live_crypto_count = CryptoPortfolio.objects.filter(user=user, environment="live").count()
        paper_crypto_count = CryptoPortfolio.objects.filter(user=user, environment="paper_live_data").count()

        return Response({
            "email": user.email,
            "username": user.username,
            "timezone": user.timezone,
            "is_staff": user.is_staff,
            "plan": {
                "name": plan.name,
                "code": plan.code,
                "max_live_portfolios": plan.max_live_portfolios,
                "max_paper_portfolios": plan.max_paper_portfolios,
                "max_broker_accounts_per_portfolio": plan.max_broker_accounts_per_portfolio,
                "allow_crypto": plan.allow_crypto,
                "max_live_crypto_portfolios": plan.max_live_crypto_portfolios,
                "max_paper_crypto_portfolios": plan.max_paper_crypto_portfolios,
            },
            "usage": {
                "live_portfolios": f"{live_count}/{plan.max_live_portfolios}",
                "paper_portfolios": f"{paper_count}/{plan.max_paper_portfolios}",
                "live_crypto_portfolios": f"{live_crypto_count}/{plan.max_live_crypto_portfolios}",
                "paper_crypto_portfolios": f"{paper_crypto_count}/{plan.max_paper_crypto_portfolios}",
            }
        })


class PortfolioViewSet(viewsets.ModelViewSet):
    serializer_class = PortfolioSerializer
    permission_classes = [permissions.IsAuthenticated]

    CLIENT_EDITABLE_FIELDS = {"name", "trading_enabled", "cash_sweep_enabled"}

    def get_queryset(self):
        # Strict multi-tenant isolation: User only sees their own portfolios
        return Portfolio.objects.filter(user=self.request.user).order_by("-created_at")

    def _require_custom_bots_access(self, portfolio):
        if portfolio.management_mode == "managed_bundles" and not self.request.user.is_staff:
            raise PermissionDenied("Este portafolio se gestiona mediante Motores Inteligentes.")

    def perform_create(self, serializer):
        from apps.portfolios.bundles import apply_client_defaults

        user = self.request.user
        requested_kind = serializer.validated_data.get("kind", "paper")
        if not user.is_staff:
            if requested_kind == "sandbox":
                raise PermissionDenied("El modo Sandbox está reservado para administradores.")
            portfolio = serializer.save(user=user, management_mode="managed_bundles")
            apply_client_defaults(portfolio, save=True)
        else:
            mode = serializer.validated_data.get("management_mode") or "custom_bots"
            portfolio = serializer.save(user=user, management_mode=mode)
            if mode == "managed_bundles":
                apply_client_defaults(portfolio, save=True)

    def perform_update(self, serializer):
        if not self.request.user.is_staff:
            forbidden = set(serializer.validated_data.keys()) - self.CLIENT_EDITABLE_FIELDS
            if forbidden:
                raise PermissionDenied(
                    f"No tienes permisos para modificar estos parámetros técnicos: {', '.join(sorted(forbidden))}."
                )
        serializer.save()

    @action(detail=True, methods=["get", "put"])
    def bundles(self, request, pk=None):
        """Obtiene o actualiza los porcentajes asignados a Motores Inteligentes."""
        from apps.portfolios.bundles import (
            BundleError,
            pending_bundle_changes_payload,
            preview_bundle_allocation_change,
            save_bundle_allocations,
        )

        portfolio = self.get_object()
        if request.method == "GET":
            rows = portfolio.bundle_allocations.select_related("bundle").all()
            return Response({
                "bundles": PortfolioBundleAllocationSerializer(rows, many=True).data,
                **pending_bundle_changes_payload(portfolio),
            })

        items = request.data.get("bundles", [])
        apply_at = request.data.get("apply_at") or "next_session"
        try:
            plan = preview_bundle_allocation_change(portfolio, items, apply_at=apply_at)
            result = save_bundle_allocations(portfolio, items, apply_at=apply_at)
        except BundleError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)

        portfolio.refresh_from_db()
        rows = portfolio.bundle_allocations.select_related("bundle").all()
        return Response({
            "apply_at": result["apply_at"],
            "changed": result["changed"],
            "plan": plan if result["changed"] else None,
            "bundles": PortfolioBundleAllocationSerializer(rows, many=True).data,
            **pending_bundle_changes_payload(portfolio),
        })

    @action(detail=True, methods=["post"], url_path="bundles/preview")
    def bundles_preview(self, request, pk=None):
        """Vista previa cliente-segura de un cambio de porcentajes de Motores Inteligentes."""
        from apps.portfolios.bundles import BundleError, preview_bundle_allocation_change

        portfolio = self.get_object()
        items = request.data.get("bundles", [])
        apply_at = request.data.get("apply_at") or "next_session"
        try:
            plan = preview_bundle_allocation_change(portfolio, items, apply_at=apply_at)
        except BundleError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        return Response(plan)

    @action(detail=True, methods=["post"], url_path="bundles/cancel-pending")
    def bundles_cancel_pending(self, request, pk=None):
        """Cancela los cambios pendientes de Motores Inteligentes del portafolio."""
        from apps.portfolios.allocation_changes import cancel_pending_changes
        from apps.portfolios.bundles import pending_bundle_changes_payload

        portfolio = self.get_object()
        cancelled = cancel_pending_changes(portfolio, ids=None)
        return Response({
            "cancelled": cancelled,
            **pending_bundle_changes_payload(portfolio),
        })

    @action(detail=True, methods=["get", "put"])
    def allocations(self, request, pk=None):
        portfolio = self.get_object()
        self._require_custom_bots_access(portfolio)
        if request.method == "GET":
            allocs = portfolio.allocations.all()
            return Response(AllocationSerializer(allocs, many=True).data)

        # PUT: solo se aplican los pesos que cambian; apply_at decide cuándo (ver allocation_changes).
        from apps.portfolios.allocation_changes import (
            AllocationChangeError, preview_allocation_change, save_allocations,
        )
        items = request.data.get("allocations", [])
        apply_at = request.data.get("apply_at") or "next_session"
        try:
            # El plan se calcula antes de guardar: describe lo que se hará con los valores actuales.
            plan = preview_allocation_change(portfolio, items, apply_at=apply_at)
            result = save_allocations(portfolio, items, apply_at=apply_at)
        except AllocationChangeError as e:
            return Response({"error": str(e)}, status=400)

        portfolio.refresh_from_db()
        return Response({
            "apply_at": result["apply_at"],
            "changed": result["changed"],
            "plan": plan if result["changed"] else None,
            "allocations": AllocationSerializer(portfolio.allocations.all(), many=True).data,
            **pending_changes_payload(portfolio),
        })

    @action(detail=True, methods=["post"], url_path="allocations/preview")
    def allocations_preview(self, request, pk=None):
        """
        Simula un cambio de pesos sin guardarlo: qué estrategias se recortan o reciben capital, el
        faltante por falta de caja y la fecha de los movimientos. Acepta los mismos campos que el PUT
        y `rebalance_frequency` opcional (frecuencia aún no guardada).
        """
        from apps.portfolios.allocation_changes import AllocationChangeError, preview_allocation_change
        portfolio = self.get_object()
        self._require_custom_bots_access(portfolio)
        freq = request.data.get("rebalance_frequency")
        if freq and freq not in dict(Portfolio.REBALANCE_FREQ_CHOICES):
            return Response({"error": f"rebalance_frequency inválida: {freq}"}, status=400)
        try:
            plan = preview_allocation_change(
                portfolio, request.data.get("allocations", []),
                apply_at=request.data.get("apply_at") or "next_session", rebalance_frequency=freq,
            )
        except AllocationChangeError as e:
            return Response({"error": str(e)}, status=400)
        return Response(plan)

    @action(detail=True, methods=["get"], url_path="allocation-changes")
    def allocation_changes(self, request, pk=None):
        """Cambios de peso pendientes (y su fecha estimada); ?history=1 incluye el historial."""
        from apps.portfolios.allocation_changes import pending_changes_plan
        portfolio = self.get_object()
        self._require_custom_bots_access(portfolio)
        data = pending_changes_payload(portfolio)
        data["plan"] = pending_changes_plan(portfolio)
        if request.query_params.get("history"):
            history = portfolio.allocation_changes.select_related("strategy").order_by("-created_at")[:100]
            data["history"] = AllocationChangeSerializer(history, many=True).data
        return Response(data)

    @action(detail=True, methods=["post"], url_path="allocation-changes/cancel")
    def cancel_allocation_changes(self, request, pk=None):
        """Cancela cambios pendientes: {"ids": [...]} o todos si no se envía `ids`."""
        from apps.portfolios.allocation_changes import cancel_pending_changes
        portfolio = self.get_object()
        self._require_custom_bots_access(portfolio)
        ids = request.data.get("ids")
        if ids is not None and not isinstance(ids, list):
            return Response({"error": "ids debe ser una lista"}, status=400)
        cancelled = cancel_pending_changes(portfolio, ids)
        return Response({"cancelled": cancelled, **pending_changes_payload(portfolio)})

    @action(detail=True, methods=["get", "post"], url_path="broker-accounts")
    def broker_accounts(self, request, pk=None):
        portfolio = self.get_object()
        if request.method == "GET":
            accounts = portfolio.broker_accounts.all()
            return Response(BrokerAccountSerializer(accounts, many=True).data)

        # Clientes no-staff solo pueden vincular brokers con conexión automática (cero broker manual)
        if not request.user.is_staff:
            req_provider = (request.data.get("provider") or "alpaca").strip().lower()
            req_mode = (request.data.get("execution_mode") or "auto").strip().lower()
            if req_provider == "manual" or req_mode == "manual":
                return Response(
                    {"error": "Solo se permiten brokers con conexión automática (ej. Alpaca)."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        # POST: Create and validate broker account
        from apps.brokers.serializers import BrokerAccountCreateSerializer
        from apps.brokers.services import BrokerAccountMismatch
        serializer = BrokerAccountCreateSerializer(data=request.data)
        if serializer.is_valid():
            try:
                account = serializer.create_for_portfolio(portfolio, serializer.validated_data)
                return Response(BrokerAccountSerializer(account).data, status=status.HTTP_201_CREATED)
            except BrokerAccountMismatch as e:
                return Response({"error": str(e), "code": "account_mismatch"}, status=status.HTTP_409_CONFLICT)
            except Exception as e:
                return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    @action(detail=True, methods=["post"], url_path="rotate-broker-key")
    def rotate_broker_key(self, request, pk=None):
        """
        Rota la API key de la cuenta Alpaca vinculada. La key nueva debe ser de la MISMA cuenta Alpaca
        (409 si es de otra: para cambiar de cuenta, POST broker-accounts con change_account=true).
        Reemplaza la credencial anterior y no toca el capital inicial ni la fecha de vinculación.
        """
        from apps.brokers.services import BrokerAccountMismatch, rotate_alpaca_credential
        portfolio = self.get_object()
        account = portfolio.broker_accounts.filter(trading_enabled=True, provider="alpaca").first()
        if not account:
            return Response({"error": "No hay cuenta Alpaca activa vinculada a este portafolio."}, status=status.HTTP_400_BAD_REQUEST)
        try:
            rotate_alpaca_credential(account, request.data.get("api_key", ""), request.data.get("secret_key", ""))
        except BrokerAccountMismatch as e:
            return Response({"error": str(e), "code": "account_mismatch"}, status=status.HTTP_409_CONFLICT)
        except ValueError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        account.refresh_from_db()
        return Response({
            "success": True,
            "account": BrokerAccountSerializer(account).data,
            "portfolio": PortfolioSerializer(portfolio).data,
        })

    @action(detail=False, methods=["post"], url_path="test-broker-connection")
    def test_broker_connection(self, request):
        """Tests credentials against the provider API (e.g. Alpaca ping /v2/account) before saving."""
        from apps.brokers.serializers import BrokerTestConnectionSerializer
        serializer = BrokerTestConnectionSerializer(data=request.data)
        if serializer.is_valid():
            return Response({
                "success": True,
                "account": serializer.validated_data.get("alpaca_account", {}),
            })
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    @action(detail=True, methods=["post"], url_path="sync-broker")
    def sync_broker(self, request, pk=None):
        """Pings connected broker (e.g. Alpaca) to refresh latest equity, cash, and buying power."""
        portfolio = self.get_object()
        from apps.brokers.services import has_usable_credential, sync_alpaca_account

        account = portfolio.broker_accounts.filter(trading_enabled=True).first()
        if not account or not has_usable_credential(account):
            return Response({"error": "No hay cuenta de broker conectada a este portafolio."}, status=status.HTTP_400_BAD_REQUEST)

        if account.provider == "alpaca":
            # El capital inicial se fija al vincular el broker; aquí sólo se refrescan saldo y movimientos.
            res = sync_alpaca_account(account)
            if not res.get("success"):
                return Response({"error": f"Error al sincronizar con Alpaca: {res.get('error')}"}, status=status.HTTP_400_BAD_REQUEST)

            return Response({
                "success": True,
                "account": BrokerAccountSerializer(account).data,
                "portfolio": PortfolioSerializer(portfolio).data,
            })
        return Response({"error": f"Proveedor '{account.provider}' no soportado para sincronización."}, status=status.HTTP_400_BAD_REQUEST)

    @action(detail=True, methods=["get", "post", "delete"], url_path="disconnect-broker")
    def disconnect_broker(self, request, pk=None):
        """
        Desvincula el broker SIN borrar nada: las cuentas quedan desactivadas (`trading_enabled=False`)
        con la credencial archivada (se borran los secretos), y se conservan posiciones lógicas, ledger,
        órdenes y conciliaciones. El portafolio queda pausado (`trading_enabled=False`): no pasa a operar
        como paper simulado. Volver a vincular la misma cuenta lo reactiva.

        GET: vista previa para el front: posiciones abiertas y si ahora se pueden cerrar (mercado abierto
        y antes del corte de envío).
        POST: con posiciones abiertas exige `confirm=true` (409 si falta). Con `close_positions=true`
        (solo en horario) envía las órdenes para cerrarlas antes de desvincular; la key se archiva
        cuando `reconcile_broker_fills` concilia esas órdenes. Sin cerrar, las posiciones siguen
        abiertas en el broker y el usuario debe cerrarlas allí si no quiere mantenerlas.
        """
        from apps.brokers.closeout import close_all_positions, close_window_status, positions_for_accounts, serialize_positions
        from apps.brokers.services import disconnect_broker_account
        from apps.notifications.telegram import send_to_telegram

        def flag(name):
            return str(request.data.get(name, request.query_params.get(name, ""))).lower() in ("1", "true", "yes")

        portfolio = self.get_object()
        accounts = list(portfolio.broker_accounts.filter(trading_enabled=True))
        if not accounts:
            return Response({"message": "No hay cuentas vinculadas.", "open_positions": []}, status=status.HTTP_200_OK)

        open_positions = serialize_positions(positions_for_accounts(portfolio, accounts))
        window = close_window_status()
        keep_msg = (
            f"Las {len(open_positions)} posiciones abiertas seguirán abiertas en el broker y la app dejará de "
            "gestionarlas: ciérralas en el broker si no deseas mantenerlas."
        )
        preview = {
            "open_positions": open_positions,
            "market_open": window["market_open"],
            "can_close_now": window["can_close_now"],
            "close_unavailable_reason": window["reason"],
            "warning": keep_msg if open_positions else "",
        }
        if request.method == "GET":
            return Response(preview)

        close = flag("close_positions")
        if open_positions and not flag("confirm"):
            return Response({
                "error": "Confirmación requerida para desvincular un broker con posiciones abiertas.",
                "code": "confirmation_required", **preview,
            }, status=status.HTTP_409_CONFLICT)
        if close and open_positions and not window["can_close_now"]:
            return Response({
                "error": f"No se pueden cerrar las posiciones ahora. {window['reason']}",
                "code": "market_closed", **preview,
            }, status=status.HTTP_400_BAD_REQUEST)

        closeout = None
        if close and open_positions:
            # Con las cuentas aún activas: el dispatcher rechaza cuentas desvinculadas.
            closeout = close_all_positions(portfolio, accounts)

        paused = portfolio.trading_enabled
        for acc in accounts:
            disconnect_broker_account(acc, archive_credential=closeout is None)
            if paused:
                acc.order_policy = {**acc.order_policy, "paused_portfolio": True}
                acc.save(update_fields=["order_policy", "updated_at"])
        if paused:
            portfolio.trading_enabled = False
            portfolio.save(update_fields=["trading_enabled"])

        if closeout is not None:
            warning = f"Se enviaron {len(closeout['orders'])} órdenes de cierre."
            if closeout["errors"]:
                warning += (" Algunas no se pudieron enviar y esas posiciones siguen abiertas en el broker: "
                            + "; ".join(closeout["errors"]))
        else:
            warning = keep_msg if open_positions else ""
        warning = (warning + " El portafolio queda pausado hasta que vuelvas a vincular la cuenta.").strip()

        send_to_telegram(
            f"⚠️ [BROKER DESVINCULADO] Portafolio: {portfolio.name}. "
            f"Cuentas: {', '.join(a.display_name for a in accounts)}. {warning}"
        )
        portfolio.refresh_from_db()
        return Response({
            "success": True,
            "message": "Broker desvinculado. El historial se conserva y el portafolio quedó pausado.",
            "warning": warning,
            "closed_positions": closeout,
            "open_positions": open_positions if closeout is None else [],
            "portfolio": PortfolioSerializer(portfolio).data,
        })

    @action(detail=True, methods=["post"], url_path="trading-state")
    def trading_state(self, request, pk=None):
        """
        Pausa o reanuda el trading del portafolio.
        En portafolios `paper` sin broker activo que tuvieron un broker desvinculado previamente,
        exige `use_local_simulator=true` para confirmar el paso explícito al simulador contable local.
        En portafolios `live` sin broker activo no permite activar trading.
        """
        from apps.brokers.services import enable_local_paper_mode, has_blocking_disconnected_broker

        def as_bool(val):
            if isinstance(val, bool):
                return val
            return str(val).lower() in ("1", "true", "yes")

        portfolio = self.get_object()
        if "trading_enabled" not in request.data:
            return Response({"error": "Debes indicar 'trading_enabled' (true o false)."}, status=status.HTTP_400_BAD_REQUEST)

        desired = as_bool(request.data.get("trading_enabled"))
        use_local_simulator = as_bool(request.data.get("use_local_simulator", False))

        if not desired:
            portfolio.trading_enabled = False
            portfolio.save(update_fields=["trading_enabled"])
            return Response({
                "success": True,
                "message": "Trading pausado.",
                "portfolio": PortfolioSerializer(portfolio).data,
            })

        has_active_broker = portfolio.broker_accounts.filter(trading_enabled=True).exists()
        if has_active_broker:
            portfolio.trading_enabled = True
            portfolio.save(update_fields=["trading_enabled"])
            return Response({
                "success": True,
                "message": "Trading reanudado.",
                "portfolio": PortfolioSerializer(portfolio).data,
            })

        if portfolio.kind != "paper":
            return Response(
                {"error": "Este portafolio requiere un broker vinculado para operar. Vincula tu cuenta primero."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if has_blocking_disconnected_broker(portfolio):
            if not use_local_simulator:
                return Response(
                    {
                        "error": "Este portafolio tenía un broker desvinculado. Confirma si deseas continuar operando en el simulador local.",
                        "code": "local_simulator_confirmation_required",
                    },
                    status=status.HTTP_409_CONFLICT,
                )
            enable_local_paper_mode(portfolio)
            portfolio.refresh_from_db()
            return Response({
                "success": True,
                "message": "Trading reanudado en modo simulador contable local.",
                "portfolio": PortfolioSerializer(portfolio).data,
            })

        portfolio.trading_enabled = True
        portfolio.save(update_fields=["trading_enabled"])
        return Response({
            "success": True,
            "message": "Trading reanudado en modo simulador contable local.",
            "portfolio": PortfolioSerializer(portfolio).data,
        })

    @action(detail=True, methods=["get"])
    def positions(self, request, pk=None):
        """Posiciones abiertas valoradas a precio actual, con PnL no realizado y apalancamiento."""
        from apps.accounting.services import open_positions
        portfolio = self.get_object()
        result = open_positions(portfolio, refresh=True)
        rows = [_jsonable(r) for r in result["positions"]]

        # Caja negra total: en portafolios managed_bundles de clientes, consolidar por símbolo y ocultar bots internos
        if portfolio.management_mode == "managed_bundles" and not request.user.is_staff:
            merged = {}
            for r in rows:
                sym = r.get("symbol") or r.get("instrument")
                if sym not in merged:
                    merged[sym] = {
                        "symbol": sym,
                        "qty": float(r.get("qty") or 0),
                        "price": float(r.get("price") or 0),
                        "market_value": float(r.get("market_value") or 0),
                        "cost_basis": float(r.get("cost_basis") or (float(r.get("qty") or 0) * float(r.get("avg_cost") or 0))),
                        "unrealized_pnl": float(r.get("unrealized_pnl") or 0),
                        "weight_pct": float(r.get("weight_pct") or 0),
                        "is_cash_sweep": bool(r.get("is_cash_sweep")),
                    }
                else:
                    m = merged[sym]
                    m["qty"] += float(r.get("qty") or 0)
                    m["market_value"] += float(r.get("market_value") or 0)
                    m["cost_basis"] += float(r.get("cost_basis") or (float(r.get("qty") or 0) * float(r.get("avg_cost") or 0)))
                    m["unrealized_pnl"] += float(r.get("unrealized_pnl") or 0)
                    m["weight_pct"] += float(r.get("weight_pct") or 0)
            sanitized = []
            for m in merged.values():
                qty = m["qty"]
                avg_cost = (m["cost_basis"] / qty) if qty else 0.0
                pnl_pct = ((m["unrealized_pnl"] / m["cost_basis"]) * 100.0) if m["cost_basis"] else 0.0
                sanitized.append({
                    "symbol": m["symbol"],
                    "qty": round(qty, 6),
                    "avg_cost": round(avg_cost, 4),
                    "price": round(m["price"], 4),
                    "market_value": round(m["market_value"], 2),
                    "unrealized_pnl": round(m["unrealized_pnl"], 2),
                    "unrealized_pnl_pct": round(pnl_pct, 2),
                    "weight_pct": round(m["weight_pct"], 2),
                    "is_cash_sweep": m["is_cash_sweep"],
                })
            rows = sorted(sanitized, key=lambda x: x["market_value"], reverse=True)

        return Response({
            "positions": rows,
            "summary": _jsonable(result["summary"]),
        })

    @action(detail=True, methods=["get"], url_path="equity-history")
    def equity_history(self, request, pk=None):
        """Historial diario de equity y cierres de los índices de referencia (?benchmarks=SPY,QQQ)."""
        from apps.accounting.services import equity_history, BENCHMARKS
        portfolio = self.get_object()
        raw = request.query_params.get("benchmarks", "SPY,QQQ")
        symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]
        data = equity_history(portfolio, symbols)
        return Response({
            "portfolio": [_jsonable(p) for p in data["portfolio"]],
            "benchmarks": {
                sym: {"name": b["name"], "series": [_jsonable(p) for p in b["series"]]}
                for sym, b in data["benchmarks"].items()
            },
            "available_benchmarks": BENCHMARKS,
        })

    @action(detail=True, methods=["get"])
    def contributions(self, request, pk=None):
        """Aportes a la cuenta: el capital inicial como primer aporte, seguido de depósitos y retiros."""
        from apps.accounting.models import LedgerEntry
        from apps.accounting.services import CASH_FLOW_TYPES
        portfolio = self.get_object()
        entries = LedgerEntry.objects.filter(
            portfolio=portfolio, entry_type__in=CASH_FLOW_TYPES
        ).order_by("effective_date", "created_at")

        rows = [{
            "id": "initial",
            "date": portfolio.created_at.date(),
            "type": "initial",
            "amount": float(portfolio.paper_initial_capital),
            "reference": "Capital inicial",
        }]
        for e in entries:
            rows.append({
                "id": e.id,
                "date": e.effective_date or e.created_at.date(),
                "type": e.entry_type,
                "amount": float(e.amount),
                "reference": e.reference,
            })
        total = sum(r["amount"] for r in rows)
        paged = _paginate(request, rows)
        if paged:
            return Response({
                "contributions": paged["items"], "total": round(total, 2),
                "count": paged["count"], "page": paged["page"], "page_size": paged["page_size"],
            })
        return Response({"contributions": rows, "total": round(total, 2)})

    @action(detail=True, methods=["get"])
    def orders(self, request, pk=None):
        portfolio = self.get_object()
        qs = (
            Order.objects.filter(portfolio=portfolio)
            .select_related("instrument")
            .prefetch_related("fills")
            .order_by("-created_at")
        )
        paged = "page" in request.query_params
        if paged:
            try:
                page = max(int(request.query_params.get("page", 1)), 1)
                size = min(max(int(request.query_params.get("page_size", 20)), 1), 100)
            except ValueError:
                page, size = 1, 20
            count = qs.count()
            orders = qs[(page - 1) * size: page * size]
        else:
            orders = qs[:50]
        data = []
        for o in orders:
            fills = list(o.fills.all())
            filled_qty = sum((f.qty for f in fills), Decimal("0"))
            avg_price = (sum((f.qty * f.fill_price for f in fills), Decimal("0")) / filled_qty) if filled_qty else None
            data.append({
                "id": o.id,
                "client_order_id": o.client_order_id,
                "instrument": o.instrument.symbol,
                "side": o.side,
                "qty": str(o.qty),
                "fill_price": str(round(avg_price, 4)) if avg_price is not None else None,
                "commission": str(sum((f.commission for f in fills), Decimal("0"))),
                "filled_at": max((f.filled_at for f in fills), default=None),
                "source": o.source,
                "status": o.status,
                "created_at": o.created_at,
            })
        if paged:
            return Response({"count": count, "page": page, "page_size": size, "results": data})
        return Response(data)

    @action(detail=True, methods=["post"], url_path="rebalance-preview")
    def rebalance_preview(self, request, pk=None):
        """Simulates rebalance calculation without placing any real or broker orders."""
        portfolio = self.get_object()
        self._require_custom_bots_access(portfolio)
        allocs = portfolio.allocations.filter(enabled=True)
        preview_targets = []
        from apps.accounting.services import portfolio_equity
        equity = portfolio_equity(portfolio)["equity"]

        for a in allocs:
            sleeve_val = equity * a.target_weight
            preview_targets.append({
                "strategy": a.strategy.name,
                "target_weight": str(a.target_weight),
                "target_capital": str(sleeve_val),
            })
        return Response({
            "portfolio_id": portfolio.id,
            "estimated_equity": str(equity),
            "targets": preview_targets,
        })

    @action(detail=True, methods=["get"], url_path="cash-sweep")
    def cash_sweep(self, request, pk=None):
        """Saldo y rendimiento del cash sweep (T-bills) del portafolio."""
        from apps.accounting.sweep_metrics import cash_sweep_metrics
        return Response(cash_sweep_metrics(self.get_object()))

    @action(detail=True, methods=["get"], url_path="drift")
    def drift(self, request, pk=None):
        """Calculates current drift and whether rebalancing threshold is exceeded."""
        portfolio = self.get_object()
        self._require_custom_bots_access(portfolio)
        return Response(portfolio.calculate_drift_metrics())


class StrategyCatalogView(APIView):
    """Catálogo de bots/estrategias individuales — restringido a Staff (caja negra para clientes)."""
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        from apps.strategies.signals.metadata import BOT_CATALOG, STRATEGIES_CATALOG
        strategies = Strategy.objects.filter(is_active=True).exclude(kind="cash_sweep").prefetch_related("versions")
        return Response({
            "instances": StrategySerializer(strategies, many=True).data,
            "bot_types": BOT_CATALOG,
            "strategies_catalog": STRATEGIES_CATALOG,
        })


class BundleCatalogView(APIView):
    """Catálogo público/autenticado de Motores Inteligentes publicados para clientes (caja negra)."""
    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        bundles = (
            RecommendedPortfolio.objects.filter(is_active=True, is_published=True)
            .order_by("display_order", "name")
        )
        return Response(ClientBundleSerializer(bundles, many=True).data)


class BrokerCatalogView(APIView):
    """Lista de brokers automáticos disponibles y próximos para la conexión de portafolios cliente."""
    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        return Response([
            {
                "provider": "alpaca",
                "name": "Alpaca Markets",
                "status": "available",
                "environments": ["live", "paper"],
                "description": "Ejecución automática 100% vía API para acciones y ETFs de EE.UU.",
            },
            {
                "provider": "ibkr",
                "name": "Interactive Brokers",
                "status": "coming_soon",
                "environments": ["live", "paper"],
                "description": "Conexión automática para cuentas globales IBKR (Próximamente).",
            },
            {
                "provider": "schwab",
                "name": "Charles Schwab",
                "status": "coming_soon",
                "environments": ["live"],
                "description": "Integración directa con cuentas Schwab (Próximamente).",
            },
        ])
