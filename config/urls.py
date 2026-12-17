from django.contrib import admin
from django.urls import path, include
from rest_framework.routers import DefaultRouter
from rest_framework_simplejwt.views import TokenRefreshView
from drf_spectacular.views import SpectacularAPIView, SpectacularSwaggerView

from apps.users.views import RegisterView, CustomTokenObtainPairView
from apps.portfolios.views import (
    BrokerCatalogView,
    BundleCatalogView,
    MeView,
    PortfolioViewSet,
    StrategyCatalogView,
)
from apps.ops.views import (
    OpsOverviewView,
    OpsStrategiesView,
    OpsStrategyCatalogView,
    OpsRecommendedPortfoliosView,
    OpsBundlesView,
    OpsBundleDetailView,
    OpsBundlePropagateView,
    OpsBundleBacktestPreviewView,
    OpsClientConfigView,
    OpsBacktestView,
    OpsKillSwitchView,
)
from apps.crypto_perps.views import (
    OpsCryptoBundlesView,
    OpsCryptoBundleDetailView,
    OpsCryptoBundlePropagateView,
)

router = DefaultRouter()
router.register(r"portfolios", PortfolioViewSet, basename="portfolio")

urlpatterns = [
    path("admin/", admin.site.urls),

    # OpenAPI Schema & Docs
    path("api/schema/", SpectacularAPIView.as_view(), name="schema"),
    path("api/docs/", SpectacularSwaggerView.as_view(url_name="schema"), name="swagger-ui"),

    # Auth Endpoints
    path("api/v1/auth/register/", RegisterView.as_view(), name="auth_register"),
    path("api/v1/auth/login/", CustomTokenObtainPairView.as_view(), name="auth_login"),
    path("api/v1/auth/token/", CustomTokenObtainPairView.as_view(), name="token_obtain_pair"),
    path("api/v1/auth/refresh/", TokenRefreshView.as_view(), name="token_refresh"),
    path("api/v1/me/", MeView.as_view(), name="me"),

    # Staff Strategy Catalog & Client Bundle/Broker Catalogs
    path("api/v1/strategies/", StrategyCatalogView.as_view(), name="public_strategies"),
    path("api/v1/bundles/", BundleCatalogView.as_view(), name="client_bundles"),
    path("api/v1/brokers/catalog/", BrokerCatalogView.as_view(), name="broker_catalog"),

    # User Portfolio Endpoints
    path("api/v1/", include(router.urls)),

    # Ops Admin Endpoints
    path("api/v1/ops/overview/", OpsOverviewView.as_view(), name="ops_overview"),
    path("api/v1/ops/strategies/", OpsStrategiesView.as_view(), name="ops_strategies"),
    path("api/v1/ops/strategy-catalog/", OpsStrategyCatalogView.as_view(), name="ops_strategy_catalog"),
    path("api/v1/ops/recommended-portfolios/", OpsRecommendedPortfoliosView.as_view(), name="ops_recommended_portfolios"),
    path("api/v1/ops/bundles/", OpsBundlesView.as_view(), name="ops_bundles"),
    path("api/v1/ops/bundles/backtest-preview/", OpsBundleBacktestPreviewView.as_view(), name="ops_bundles_backtest_preview"),
    path("api/v1/ops/bundles/<int:pk>/", OpsBundleDetailView.as_view(), name="ops_bundle_detail"),
    path("api/v1/ops/bundles/<int:pk>/propagate/", OpsBundlePropagateView.as_view(), name="ops_bundle_propagate"),
    path("api/v1/ops/crypto-bundles/", OpsCryptoBundlesView.as_view(), name="ops_crypto_bundles"),
    path("api/v1/ops/crypto-bundles/<int:pk>/", OpsCryptoBundleDetailView.as_view(), name="ops_crypto_bundle_detail"),
    path("api/v1/ops/crypto-bundles/<int:pk>/propagate/", OpsCryptoBundlePropagateView.as_view(), name="ops_crypto_bundle_propagate"),
    path("api/v1/ops/client-config/", OpsClientConfigView.as_view(), name="ops_client_config"),
    path("api/v1/ops/backtests/", OpsBacktestView.as_view(), name="ops_backtests"),
    path("api/v1/ops/kill-switch/", OpsKillSwitchView.as_view(), name="ops_kill_switch"),

    # Isolated Crypto 24/7 Perpetual Futures (Staff + Client Managed Bundles)
    path("api/v1/crypto/", include("apps.crypto_perps.urls")),
]
