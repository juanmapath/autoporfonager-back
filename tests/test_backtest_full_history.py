from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from django.contrib.auth import get_user_model
from rest_framework.test import APIClient

from apps.strategies.backtest import BacktestEngine, fetch_historical_ohlcv
from apps.strategies.models import BacktestRun


def _synthetic_ohlcv(start="2005-01-03", periods=400, seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=periods)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, periods)))
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(periods, 1_000_000.0),
        },
        index=idx,
    )


def test_fetch_historical_ohlcv_full_history_uses_period_max():
    df_mock = _synthetic_ohlcv(start="1999-03-10", periods=100)
    with patch("yfinance.download", return_value=df_mock) as mock_dl:
        df = fetch_historical_ohlcv("QQQ", "max", "1999-06-01")
        mock_dl.assert_called_once()
        _, kwargs = mock_dl.call_args
        assert kwargs.get("period") == "max"
        assert "start" not in kwargs
        assert str(df.index[0].date()) == "1999-03-10"
        assert df.index[-1] <= pd.Timestamp("1999-06-01")


def test_run_for_config_full_history_resolves_actual_start_and_end_dates():
    df_mock = _synthetic_ohlcv(start="2001-01-02", periods=250)
    with patch("apps.strategies.backtest.fetch_historical_ohlcv", return_value=df_mock):
        res = BacktestEngine(initial_cash=50000.0).run_for_config(
            bot_type="one_strategy",
            traded_symbol="QQQ",
            strategies=[{"strategy_name": "TrendFollowing_GoldCross", "params": [10, 30]}],
            start_date="max",
            end_date="2025-01-01",
            leverage=1.0,
            max_leverage=2.0,
            leverage_policy={"type": "fixed"},
        )
    assert res["start_date"] == str(df_mock.index[0].date())
    assert res["end_date"] == str(df_mock.index[-1].date())
    assert res["applied_leverage"]["leverage_policy"]["type"] == "fixed"


@pytest.mark.django_db
def test_ops_backtest_view_accepts_full_history_and_leverage_policy():
    User = get_user_model()
    admin = User.objects.create_superuser(username="bt_admin", email="bt@test.local", password="secret")
    client = APIClient()
    client.force_authenticate(user=admin)

    df_mock = _synthetic_ohlcv(start="2005-01-03", periods=250)
    with patch("apps.strategies.backtest.fetch_historical_ohlcv", return_value=df_mock):
        resp = client.post(
            "/api/v1/ops/backtests/",
            {
                "bot_type": "one_strategy",
                "traded_symbol": "QQQ",
                "strategies": [{"strategy_name": "TrendFollowing_GoldCross", "params": [10, 30]}],
                "start_date": "max",
                "full_history": True,
                "end_date": "2026-01-01",
                "initial_capital": 100000,
                "leverage": 1.0,
                "max_leverage": 2.0,
                "leverage_policy": {
                    "type": "regime_pf",
                    "providers": ["macro"],
                    "min_trades": 3,
                    "lookback_years": 15,
                },
            },
            format="json",
        )

    assert resp.status_code == 201, resp.data
    assert resp.data["start_date"] == "2005-01-03"
    assert resp.data["applied_leverage"]["leverage_policy"]["type"] == "regime_pf"
    assert resp.data["applied_leverage"]["leverage_policy"]["providers"] == ["macro"]
    assert resp.data["applied_leverage"]["leverage_policy"]["min_trades"] == 3
    assert resp.data["applied_leverage"]["leverage_policy"]["lookback_years"] == 15

    run = BacktestRun.objects.get(id=resp.data["id"])
    assert str(run.start_date) == "2005-01-03"
