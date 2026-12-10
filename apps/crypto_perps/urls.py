from django.urls import path
from apps.crypto_perps.views import (
    CryptoCredentialListCreateView,
    CryptoPortfolioDetailView,
    CryptoPortfolioKillSwitchView,
    CryptoPortfolioListCreateView,
    CryptoPortfolioRunCycleView,
    CryptoPortfolioSymbolManageView,
    CryptoPortfolioSyncView,
    CryptoSymbolAddView,
    CryptoSymbolListView,
    CryptoSymbolSeedRecommendedView,
)

urlpatterns = [
    path("symbols/", CryptoSymbolListView.as_view(), name="crypto_symbols_list"),
    path("symbols/add/", CryptoSymbolAddView.as_view(), name="crypto_symbols_add"),
    path("symbols/seed/", CryptoSymbolSeedRecommendedView.as_view(), name="crypto_symbols_seed"),
    path("credentials/", CryptoCredentialListCreateView.as_view(), name="crypto_credentials"),
    path("portfolios/", CryptoPortfolioListCreateView.as_view(), name="crypto_portfolios"),
    path("portfolios/<int:pk>/", CryptoPortfolioDetailView.as_view(), name="crypto_portfolio_detail"),
    path("portfolios/<int:pk>/symbols/", CryptoPortfolioSymbolManageView.as_view(), name="crypto_portfolio_symbol_manage"),
    path("portfolios/<int:pk>/symbols/<int:symbol_id>/", CryptoPortfolioSymbolManageView.as_view(), name="crypto_portfolio_symbol_delete"),
    path("portfolios/<int:pk>/sync/", CryptoPortfolioSyncView.as_view(), name="crypto_portfolio_sync"),
    path("portfolios/<int:pk>/run-cycle/", CryptoPortfolioRunCycleView.as_view(), name="crypto_portfolio_run_cycle"),
    path("portfolios/<int:pk>/kill-switch/", CryptoPortfolioKillSwitchView.as_view(), name="crypto_portfolio_kill_switch"),
]
