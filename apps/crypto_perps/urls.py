from django.urls import path
from apps.crypto_perps.views import (
    ClientCryptoBundleCatalogView,
    ClientCryptoCredentialDetailView,
    ClientCryptoCredentialListCreateView,
    ClientCryptoCredentialTestView,
    ClientCryptoExchangeCatalogView,
    ClientCryptoPortfolioDetailView,
    ClientCryptoPortfolioKillSwitchView,
    ClientCryptoPortfolioListCreateView,
    ClientCryptoPortfolioSyncView,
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
    # Staff Advanced Crypto 24/7 Endpoints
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

    # Client Black-Box Crypto 24/7 Endpoints
    path("bundles/", ClientCryptoBundleCatalogView.as_view(), name="client_crypto_bundles"),
    path("exchanges/catalog/", ClientCryptoExchangeCatalogView.as_view(), name="client_crypto_exchanges_catalog"),
    path("client/credentials/test/", ClientCryptoCredentialTestView.as_view(), name="client_crypto_credentials_test"),
    path("client/credentials/", ClientCryptoCredentialListCreateView.as_view(), name="client_crypto_credentials"),
    path("client/credentials/<int:pk>/", ClientCryptoCredentialDetailView.as_view(), name="client_crypto_credential_detail"),
    path("client/portfolios/", ClientCryptoPortfolioListCreateView.as_view(), name="client_crypto_portfolios"),
    path("client/portfolios/<int:pk>/", ClientCryptoPortfolioDetailView.as_view(), name="client_crypto_portfolio_detail"),
    path("client/portfolios/<int:pk>/sync/", ClientCryptoPortfolioSyncView.as_view(), name="client_crypto_portfolio_sync"),
    path("client/portfolios/<int:pk>/kill-switch/", ClientCryptoPortfolioKillSwitchView.as_view(), name="client_crypto_portfolio_kill_switch"),
]
