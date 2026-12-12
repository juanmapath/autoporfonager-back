"""
Lightweight, resilient Binance USD-M Perpetual Futures (fapi) REST client.
Supports both Live (https://fapi.binance.com) and Testnet (https://testnet.binancefuture.com),
optional BINANCE_PROXY_URL, server-time offset sync, HMAC-SHA256 signing, and automatic retries.
"""
import hashlib
import hmac
import logging
import time
import urllib.parse
from decimal import Decimal
from typing import Any, Dict, List, Optional

import requests
from django.conf import settings

logger = logging.getLogger(__name__)

LIVE_BASE_URL = "https://fapi.binance.com"
TESTNET_BASE_URL = "https://testnet.binancefuture.com"


class BinanceAPIError(Exception):
    def __init__(self, status_code: int, code: Optional[int], message: str):
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(f"Binance fapi error HTTP {status_code} (code={code}): {message}")


class BinanceFuturesClient:
    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        environment: str = "live",
        timeout: int = 12,
        proxy_url: Optional[str] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.api_secret = (api_secret or "").strip()
        self.environment = environment
        self.base_url = TESTNET_BASE_URL if environment == "testnet" else LIVE_BASE_URL
        self.timeout = timeout
        self.session = requests.Session()
        if self.api_key:
            self.session.headers.update({"X-MBX-APIKEY": self.api_key})

        effective_proxy = proxy_url if proxy_url is not None else getattr(settings, "BINANCE_PROXY_URL", "")
        if effective_proxy:
            self.session.proxies.update({"http": effective_proxy, "https": effective_proxy})

        self._time_offset_ms: int = 0
        self._time_synced: bool = False

    def sync_server_time(self) -> int:
        data = self._request("GET", "/fapi/v1/time", signed=False)
        server_ms = int(data["serverTime"])
        local_ms = int(time.time() * 1000)
        self._time_offset_ms = server_ms - local_ms
        self._time_synced = True
        return self._time_offset_ms

    def _timestamp_ms(self) -> int:
        if not self._time_synced:
            try:
                self.sync_server_time()
            except Exception as e:
                logger.warning(f"Could not sync Binance server time: {e}")
        return int(time.time() * 1000) + self._time_offset_ms

    def _sign_params(self, params: Dict[str, Any]) -> str:
        clean = {k: v for k, v in params.items() if v is not None}
        clean["timestamp"] = self._timestamp_ms()
        clean.setdefault("recvWindow", 10000)
        query = urllib.parse.urlencode(clean, doseq=True)
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            query.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"{query}&signature={signature}"

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        signed: bool = False,
        max_retries: int = 3,
    ) -> Any:
        url = f"{self.base_url}{path}"
        params = dict(params or {})

        for attempt in range(1, max_retries + 1):
            try:
                if signed:
                    if not self.api_key or not self.api_secret:
                        raise BinanceAPIError(401, -2014, "Missing Binance API key or secret")
                    qs = self._sign_params(params)
                    full_url = f"{url}?{qs}"
                    resp = self.session.request(method, full_url, timeout=self.timeout)
                else:
                    resp = self.session.request(method, url, params=params, timeout=self.timeout)

                if resp.status_code == 200:
                    return resp.json()

                try:
                    err_json = resp.json()
                    err_code = err_json.get("code")
                    err_msg = err_json.get("msg", resp.text[:250])
                except Exception:
                    err_code = None
                    err_msg = resp.text[:250]

                # Timestamp drift error (-1021): resync and retry once
                if err_code == -1021 and attempt < max_retries:
                    self.sync_server_time()
                    continue

                # Transient rate limit or 5xx: exponential backoff
                if resp.status_code in (429, 418, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
                    continue

                raise BinanceAPIError(resp.status_code, err_code, err_msg)

            except requests.RequestException as exc:
                if attempt < max_retries:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
                    continue
                raise BinanceAPIError(0, None, f"Network error: {exc}") from exc

    # ------------------------------------------------------------------
    # Public Market Data (fapi.binance.com)
    # ------------------------------------------------------------------
    def get_exchange_info(self) -> Dict[str, Any]:
        return self._request("GET", "/fapi/v1/exchangeInfo", signed=False)

    def get_24h_tickers(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/fapi/v1/ticker/24hr", signed=False)

    def get_mark_prices(self, symbol: Optional[str] = None) -> Any:
        params = {"symbol": symbol} if symbol else {}
        return self._request("GET", "/fapi/v1/premiumIndex", params=params, signed=False)

    def get_klines(
        self,
        symbol: str,
        interval: str = "8h",
        limit: int = 500,
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
    ) -> List[List[Any]]:
        params: Dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms
        return self._request("GET", "/fapi/v1/klines", params=params, signed=False)

    def get_funding_rates(
        self,
        symbol: str,
        limit: int = 100,
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"symbol": symbol, "limit": limit}
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms
        return self._request("GET", "/fapi/v1/fundingRate", params=params, signed=False)

    # ------------------------------------------------------------------
    # Account, Positions & Risk Configuration (Signed)
    # ------------------------------------------------------------------
    def get_account(self) -> Dict[str, Any]:
        return self._request("GET", "/fapi/v2/account", signed=True)

    def get_position_mode(self) -> bool:
        """Returns True if Hedge Mode (dualSidePosition), False if One-Way Mode."""
        res = self._request("GET", "/fapi/v1/positionSide/dual", signed=True)
        return bool(res.get("dualSidePosition", False))

    def set_one_way_mode(self) -> Dict[str, Any]:
        # Only attempt POST if the account is actually in Hedge Mode (dualSidePosition=True);
        # Binance rejects POST /positionSide/dual with -4067/-4068 whenever any order/position exists.
        try:
            if not self.get_position_mode():
                return {"msg": "already_one_way"}
        except Exception:
            pass
        try:
            return self._request(
                "POST",
                "/fapi/v1/positionSide/dual",
                params={"dualSidePosition": "false"},
                signed=True,
            )
        except BinanceAPIError as e:
            # -4059: No need to change | -4067/-4068: open orders/positions exist
            if e.code in (-4059, -4067, -4068):
                return {"msg": f"skipped_code_{e.code}"}
            raise

    def set_margin_type(self, symbol: str, margin_type: str = "CROSSED") -> Dict[str, Any]:
        try:
            return self._request(
                "POST",
                "/fapi/v1/marginType",
                params={"symbol": symbol, "marginType": margin_type},
                signed=True,
            )
        except BinanceAPIError as e:
            # -4046: No need to change | -4047/-4048: open orders/positions exist on symbol
            if e.code in (-4046, -4047, -4048):
                return {"msg": f"skipped_code_{e.code}"}
            raise

    def set_leverage(self, symbol: str, leverage: int = 3) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/fapi/v1/leverage",
            params={"symbol": symbol, "leverage": int(leverage)},
            signed=True,
        )

    def get_position_risk(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"symbol": symbol} if symbol else {}
        return self._request("GET", "/fapi/v2/positionRisk", params=params, signed=True)

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"symbol": symbol} if symbol else {}
        return self._request("GET", "/fapi/v1/openOrders", params=params, signed=True)

    def get_open_algo_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetches active conditional/algo orders (STOP_MARKET, etc.) via Binance Algo Order API."""
        params = {"symbol": symbol} if symbol else {}
        res = self._request("GET", "/fapi/v1/openAlgoOrders", params=params, signed=True)
        if isinstance(res, dict):
            return res.get("orders") or res.get("data") or []
        return res if isinstance(res, list) else []

    def get_algo_order(self, algo_id: Optional[str] = None, client_algo_id: Optional[str] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        if algo_id:
            params["algoId"] = algo_id
        if client_algo_id:
            params["clientAlgoId"] = client_algo_id
        return self._request("GET", "/fapi/v1/algoOrder", params=params, signed=True)

    def get_order(self, symbol: str, order_id: Optional[str] = None, client_order_id: Optional[str] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {"symbol": symbol}
        if order_id:
            params["orderId"] = order_id
        if client_order_id:
            params["origClientOrderId"] = client_order_id
        return self._request("GET", "/fapi/v1/order", params=params, signed=True)

    def get_income_history(
        self,
        income_type: str = "FUNDING_FEE",
        symbol: Optional[str] = None,
        start_time_ms: Optional[int] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"incomeType": income_type, "limit": limit}
        if symbol:
            params["symbol"] = symbol
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        return self._request("GET", "/fapi/v1/income", params=params, signed=True)

    def get_user_trades(
        self,
        symbol: str,
        order_id: Optional[str] = None,
        start_time_ms: Optional[int] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Fetches exact executed fills and commissions for a symbol / orderId."""
        params: Dict[str, Any] = {"symbol": symbol, "limit": limit}
        if order_id is not None:
            params["orderId"] = order_id
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        return self._request("GET", "/fapi/v1/userTrades", params=params, signed=True)

    # ------------------------------------------------------------------
    # Order Placement & Cancellation (Signed)
    # ------------------------------------------------------------------
    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: Decimal,
        reduce_only: bool = False,
        client_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side.upper(),
            "type": "MARKET",
            "quantity": format(quantity.normalize(), "f"),
            "newOrderRespType": "RESULT",
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        if client_order_id:
            params["newClientOrderId"] = client_order_id[:36]
        return self._request("POST", "/fapi/v1/order", params=params, signed=True)

    def place_stop_market_order(
        self,
        symbol: str,
        side: str,
        stop_price: Decimal,
        quantity: Decimal,
        reduce_only: bool = True,
        working_type: str = "MARK_PRICE",
        client_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Places a conditional STOP_MARKET order via Binance USD-M Futures Algo Order API
        (POST /fapi/v1/algoOrder). Replaces legacy /fapi/v1/order which now returns -4120.
        """
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side.upper(),
            "algoType": "CONDITIONAL",
            "type": "STOP_MARKET",
            "triggerPrice": format(stop_price.normalize(), "f"),
            "quantity": format(quantity.normalize(), "f"),
            "workingType": working_type,
            "priceProtect": "TRUE",
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        if client_order_id:
            params["clientAlgoId"] = client_order_id[:36]
        return self._request("POST", "/fapi/v1/algoOrder", params=params, signed=True)

    def cancel_algo_order(self, algo_id: str) -> Dict[str, Any]:
        try:
            return self._request(
                "DELETE",
                "/fapi/v1/algoOrder",
                params={"algoId": algo_id},
                signed=True,
            )
        except BinanceAPIError as e:
            # Ignore already cancelled / triggered / unknown algo order
            if e.code in (-2011, -2013, -4120, -4000):
                return {"status": "ALREADY_GONE", "algoId": algo_id}
            raise

    def cancel_order(self, symbol: str, order_id: str) -> Dict[str, Any]:
        try:
            return self._request(
                "DELETE",
                "/fapi/v1/order",
                params={"symbol": symbol, "orderId": order_id},
                signed=True,
            )
        except BinanceAPIError as e:
            # -2011: Unknown order sent (already filled or cancelled)
            if e.code == -2011:
                return {"status": "ALREADY_GONE", "orderId": order_id}
            raise

    def cancel_all_open_orders(self, symbol: str) -> Dict[str, Any]:
        return self._request("DELETE", "/fapi/v1/allOpenOrders", params={"symbol": symbol}, signed=True)

    def test_connection(self) -> Dict[str, Any]:
        """Verifies API key, One-Way mode, and returns wallet/margin balance."""
        try:
            self.sync_server_time()
            acc = self.get_account()
            is_hedge = self.get_position_mode()
            return {
                "ok": True,
                "environment": self.environment,
                "can_trade": bool(acc.get("canTrade", False)),
                "total_wallet_balance": float(acc.get("totalWalletBalance", 0.0)),
                "total_margin_balance": float(acc.get("totalMarginBalance", 0.0)),
                "total_unrealized_profit": float(acc.get("totalUnrealizedProfit", 0.0)),
                "available_balance": float(acc.get("availableBalance", 0.0)),
                "is_hedge_mode": is_hedge,
            }
        except Exception as exc:
            return {"ok": False, "environment": self.environment, "error": str(exc)}
