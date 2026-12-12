"""
Execution Adapters abstracting Binance USD-M Futures (Live & Testnet) and
the internal Paper Simulator powered by real Binance fapi prices & funding.
"""
import logging
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Optional

from django.utils import timezone

from apps.crypto_perps.binance_client import BinanceAPIError, BinanceFuturesClient
from apps.crypto_perps.models import CryptoExchangeSymbol, CryptoPortfolio, CryptoPortfolioSymbol

logger = logging.getLogger(__name__)

PAPER_TAKER_FEE = Decimal("0.0005")   # 0.05% taker fee (Binance Futures standard)
PAPER_SLIPPAGE = Decimal("0.0006")    # 0.06% average market slippage


@dataclass
class ExchangePositionInfo:
    symbol: str
    position_amt: Decimal        # >0 Long, <0 Short, 0 Flat
    entry_price: Decimal
    unrealized_pnl: Decimal
    mark_price: Decimal
    liquidation_price: Decimal


@dataclass
class ExchangeStopOrderInfo:
    symbol: str
    order_id: str
    side: str
    stop_price: Decimal
    qty: Decimal
    status: str


@dataclass
class FillResult:
    exchange_order_id: str
    fill_price: Decimal
    qty: Decimal
    fee_usdt: Decimal
    status: str
    raw: dict


@dataclass
class AccountBalanceInfo:
    wallet_balance_usdt: Decimal
    equity_usdt: Decimal          # MTM margin balance
    unrealized_pnl_usdt: Decimal
    available_balance_usdt: Decimal


class BaseExecutionAdapter:
    def __init__(self, portfolio: CryptoPortfolio):
        self.portfolio = portfolio

    def ensure_symbol_settings(self, symbol: str) -> None:
        raise NotImplementedError

    def fetch_balance(self) -> AccountBalanceInfo:
        raise NotImplementedError

    def fetch_open_positions(self) -> Dict[str, ExchangePositionInfo]:
        raise NotImplementedError

    def fetch_open_stop_orders(self) -> Dict[str, List[ExchangeStopOrderInfo]]:
        raise NotImplementedError

    def place_market_order(
        self,
        ex_sym: CryptoExchangeSymbol,
        side: str,
        qty: Decimal,
        reduce_only: bool,
        decision_price: Decimal,
        client_order_id: str,
    ) -> FillResult:
        raise NotImplementedError

    def place_stop_market(
        self,
        ex_sym: CryptoExchangeSymbol,
        side: str,
        stop_price: Decimal,
        qty: Decimal,
        client_order_id: str,
    ) -> ExchangeStopOrderInfo:
        raise NotImplementedError

    def cancel_stop_order(self, symbol: str, order_id: str) -> None:
        raise NotImplementedError

    def fetch_order_execution(self, symbol: str, order_id: str) -> Optional[FillResult]:
        """Fetches exact executed avgPrice, qty and real commission for a filled order (e.g. STOP_MARKET)."""
        return None

    def fetch_income_events(self, income_type: str, start_time_ms: Optional[int] = None) -> List[Dict]:
        """Fetches Binance /fapi/v1/income records (FUNDING_FEE or TRANSFER)."""
        return []


class BinanceExecutionAdapter(BaseExecutionAdapter):
    """Real execution adapter against Binance USD-M Futures (live or testnet)."""

    def __init__(self, portfolio: CryptoPortfolio, client: Optional[BinanceFuturesClient] = None):
        super().__init__(portfolio)
        if client is not None:
            self.client = client
        else:
            if not portfolio.credential or portfolio.credential.is_archived:
                raise RuntimeError(f"El portafolio {portfolio.name} no tiene credenciales de Binance activas.")
            secrets = portfolio.credential.get_secrets()
            self.client = BinanceFuturesClient(
                api_key=secrets.get("api_key", ""),
                api_secret=secrets.get("api_secret", ""),
                environment="testnet" if portfolio.environment == "testnet" else "live",
            )
        self._initialized_symbols: set = set()
        self._one_way_checked: bool = False

    def ensure_symbol_settings(self, symbol: str) -> None:
        if not self._one_way_checked:
            self.client.set_one_way_mode()
            self._one_way_checked = True
        if symbol in self._initialized_symbols:
            return
        self.client.set_margin_type(symbol, "CROSSED")
        self.client.set_leverage(symbol, int(self.portfolio.nominal_leverage))
        self._initialized_symbols.add(symbol)

    def fetch_balance(self) -> AccountBalanceInfo:
        acc = self.client.get_account()
        return AccountBalanceInfo(
            wallet_balance_usdt=Decimal(str(acc.get("totalWalletBalance", "0"))),
            equity_usdt=Decimal(str(acc.get("totalMarginBalance", "0"))),
            unrealized_pnl_usdt=Decimal(str(acc.get("totalUnrealizedProfit", "0"))),
            available_balance_usdt=Decimal(str(acc.get("availableBalance", "0"))),
        )

    def fetch_open_positions(self) -> Dict[str, ExchangePositionInfo]:
        rows = self.client.get_position_risk()
        out: Dict[str, ExchangePositionInfo] = {}
        for r in rows:
            amt = Decimal(str(r.get("positionAmt", "0")))
            if amt == 0:
                continue
            sym = r["symbol"]
            out[sym] = ExchangePositionInfo(
                symbol=sym,
                position_amt=amt,
                entry_price=Decimal(str(r.get("entryPrice", "0"))),
                unrealized_pnl=Decimal(str(r.get("unRealizedProfit", "0"))),
                mark_price=Decimal(str(r.get("markPrice", "0"))),
                liquidation_price=Decimal(str(r.get("liquidationPrice", "0"))),
            )
        return out

    def fetch_open_stop_orders(self) -> Dict[str, List[ExchangeStopOrderInfo]]:
        out: Dict[str, List[ExchangeStopOrderInfo]] = {}
        # 1) Query Binance Algo Order API (/fapi/v1/openAlgoOrders) — mandatory for STOP_MARKET
        try:
            algo_rows = self.client.get_open_algo_orders()
            for r in algo_rows:
                otype = str(r.get("orderType") or r.get("type") or "").upper()
                if otype not in ("STOP_MARKET", "STOP", ""):
                    continue
                sym = r.get("symbol")
                if not sym:
                    continue
                out.setdefault(sym, []).append(
                    ExchangeStopOrderInfo(
                        symbol=sym,
                        order_id=str(r.get("algoId") or r.get("orderId") or ""),
                        side=str(r.get("side", "")).upper(),
                        stop_price=Decimal(str(r.get("triggerPrice") or r.get("stopPrice") or "0")),
                        qty=Decimal(str(r.get("quantity") or r.get("origQty") or "0")),
                        status=str(r.get("algoStatus") or r.get("status") or "WORKING"),
                    )
                )
        except Exception as e:
            logger.warning(f"Could not fetch openAlgoOrders: {e}")

        # 2) Also check legacy openOrders in case any manual stop order exists
        try:
            for r in self.client.get_open_orders():
                if r.get("type") not in ("STOP_MARKET", "STOP"):
                    continue
                sym = r["symbol"]
                out.setdefault(sym, []).append(
                    ExchangeStopOrderInfo(
                        symbol=sym,
                        order_id=str(r["orderId"]),
                        side=r["side"],
                        stop_price=Decimal(str(r.get("stopPrice", "0"))),
                        qty=Decimal(str(r.get("origQty", "0"))),
                        status=r.get("status", "NEW"),
                    )
                )
        except Exception as e:
            logger.warning(f"Could not fetch openOrders: {e}")
        return out

    def _fetch_real_commission_usdt(self, symbol: str, order_id: str, fallback_notional: Decimal) -> Decimal:
        """
        Queries /fapi/v1/userTrades for the exact commission charged by Binance on `order_id`.
        Converts BNB fees to USDT using BNBUSDT mark price if applicable; falls back cleanly to 0.05%.
        """
        if not order_id:
            return fallback_notional * PAPER_TAKER_FEE
        try:
            trades = self.client.get_user_trades(symbol=symbol, order_id=order_id, limit=50)
            if not trades:
                return fallback_notional * PAPER_TAKER_FEE
            total_usdt = Decimal("0")
            bnb_px: Optional[Decimal] = None
            for tr in trades:
                comm = abs(Decimal(str(tr.get("commission", "0"))))
                asset = str(tr.get("commissionAsset", "USDT")).upper()
                if comm == 0:
                    continue
                if asset in ("USDT", "USDC", "BUSD", "FDUSD"):
                    total_usdt += comm
                elif asset == "BNB":
                    if bnb_px is None:
                        try:
                            m = self.client.get_mark_prices("BNBUSDT")
                            bnb_px = Decimal(str(m.get("markPrice", "0")))
                        except Exception:
                            bnb_px = Decimal("0")
                    total_usdt += comm * bnb_px if bnb_px > 0 else Decimal("0")
                else:
                    total_usdt += comm
            return total_usdt if total_usdt > 0 else (fallback_notional * PAPER_TAKER_FEE)
        except Exception as e:
            logger.warning(f"Could not fetch exact userTrades commission for {symbol}/{order_id}: {e}")
            return fallback_notional * PAPER_TAKER_FEE

    def place_market_order(
        self,
        ex_sym: CryptoExchangeSymbol,
        side: str,
        qty: Decimal,
        reduce_only: bool,
        decision_price: Decimal,
        client_order_id: str,
    ) -> FillResult:
        self.ensure_symbol_settings(ex_sym.symbol)
        res = self.client.place_market_order(
            symbol=ex_sym.symbol,
            side=side,
            quantity=qty,
            reduce_only=reduce_only,
            client_order_id=client_order_id,
        )
        avg_px = Decimal(str(res.get("avgPrice") or "0"))
        exec_qty = Decimal(str(res.get("executedQty") or qty))
        order_id = str(res.get("orderId", ""))
        if avg_px <= 0 and order_id:
            # Market order avgPrice sometimes settles milliseconds after POST; query once to capture exact fill
            import time
            time.sleep(0.25)
            try:
                settled = self.client.get_order(symbol=ex_sym.symbol, order_id=order_id)
                settled_px = Decimal(str(settled.get("avgPrice") or "0"))
                if settled_px > 0:
                    avg_px = settled_px
                settled_qty = Decimal(str(settled.get("executedQty") or "0"))
                if settled_qty > 0:
                    exec_qty = settled_qty
            except Exception:
                pass
        if avg_px <= 0:
            avg_px = decision_price
        real_fee = self._fetch_real_commission_usdt(ex_sym.symbol, order_id, exec_qty * avg_px)
        return FillResult(
            exchange_order_id=order_id,
            fill_price=avg_px,
            qty=exec_qty,
            fee_usdt=real_fee,
            status="filled" if res.get("status") in ("FILLED", "PARTIALLY_FILLED") else "new",
            raw=res,
        )

    def fetch_order_execution(self, symbol: str, order_id: str) -> Optional[FillResult]:
        if not order_id:
            return None
        # 1) Try Algo Order lookup first (for STOP_MARKET orders created via /fapi/v1/algoOrder)
        try:
            algo_res = self.client.get_algo_order(algo_id=order_id)
            actual_oid = str(algo_res.get("actualOrderId") or "")
            actual_px = Decimal(str(algo_res.get("actualPrice") or "0"))
            qty = Decimal(str(algo_res.get("quantity") or "0"))
            if actual_oid:
                try:
                    child = self.client.get_order(symbol=symbol, order_id=actual_oid)
                    child_px = Decimal(str(child.get("avgPrice") or "0"))
                    child_qty = Decimal(str(child.get("executedQty") or qty))
                    if child_px > 0:
                        actual_px = child_px
                    if child_qty > 0:
                        qty = child_qty
                except Exception:
                    pass
                if actual_px > 0:
                    real_fee = self._fetch_real_commission_usdt(symbol, actual_oid, qty * actual_px)
                    return FillResult(
                        exchange_order_id=actual_oid,
                        fill_price=actual_px,
                        qty=qty,
                        fee_usdt=real_fee,
                        status=str(algo_res.get("algoStatus", "finished")).lower(),
                        raw=algo_res,
                    )
            elif actual_px > 0:
                return FillResult(
                    exchange_order_id=order_id,
                    fill_price=actual_px,
                    qty=qty,
                    fee_usdt=qty * actual_px * PAPER_TAKER_FEE,
                    status=str(algo_res.get("algoStatus", "finished")).lower(),
                    raw=algo_res,
                )
        except Exception:
            pass

        # 2) Fallback to standard /fapi/v1/order lookup
        try:
            res = self.client.get_order(symbol=symbol, order_id=order_id)
            avg_px = Decimal(str(res.get("avgPrice") or "0"))
            exec_qty = Decimal(str(res.get("executedQty") or "0"))
            if avg_px <= 0:
                return None
            real_fee = self._fetch_real_commission_usdt(symbol, order_id, exec_qty * avg_px)
            return FillResult(
                exchange_order_id=str(res.get("orderId", order_id)),
                fill_price=avg_px,
                qty=exec_qty,
                fee_usdt=real_fee,
                status=str(res.get("status", "")).lower(),
                raw=res,
            )
        except Exception as e:
            logger.warning(f"Could not fetch executed order {symbol}/{order_id}: {e}")
            return None

    def fetch_income_events(self, income_type: str, start_time_ms: Optional[int] = None) -> List[Dict]:
        try:
            return self.client.get_income_history(
                income_type=income_type,
                start_time_ms=start_time_ms,
                limit=200,
            )
        except Exception as e:
            logger.warning(f"Could not fetch Binance income ({income_type}): {e}")
            return []

    def place_stop_market(
        self,
        ex_sym: CryptoExchangeSymbol,
        side: str,
        stop_price: Decimal,
        qty: Decimal,
        client_order_id: str,
    ) -> ExchangeStopOrderInfo:
        self.ensure_symbol_settings(ex_sym.symbol)
        res = self.client.place_stop_market_order(
            symbol=ex_sym.symbol,
            side=side,
            stop_price=stop_price,
            quantity=qty,
            reduce_only=True,
            working_type="MARK_PRICE",
            client_order_id=client_order_id,
        )
        return ExchangeStopOrderInfo(
            symbol=ex_sym.symbol,
            order_id=str(res.get("algoId") or res.get("orderId") or ""),
            side=side.upper(),
            stop_price=stop_price,
            qty=qty,
            status=str(res.get("algoStatus") or res.get("status") or "WORKING"),
        )

    def cancel_stop_order(self, symbol: str, order_id: str) -> None:
        if not order_id:
            return
        try:
            self.client.cancel_algo_order(order_id)
            return
        except BinanceAPIError as e:
            logger.warning(f"Cancel Algo SL {symbol}/{order_id} fallback to standard cancel: {e}")
        try:
            self.client.cancel_order(symbol, order_id)
        except BinanceAPIError as e:
            logger.warning(f"Cancel SL {symbol}/{order_id} non-fatal warning: {e}")


class PaperLiveExecutionAdapter(BaseExecutionAdapter):
    """
    Paper simulator operating on real Binance fapi klines, mark prices and funding.
    Maintains simulated wallet balance, unrealized PnL, taker fees (0.05%) and slippage (0.06%).
    """

    def ensure_symbol_settings(self, symbol: str) -> None:
        return None

    def fetch_balance(self) -> AccountBalanceInfo:
        unrealized = Decimal("0")
        used_margin = Decimal("0")
        lev = Decimal(max(1, int(self.portfolio.nominal_leverage)))

        links = self.portfolio.symbols.exclude(position=0).select_related("exchange_symbol")
        for ps in links:
            mark = ps.exchange_symbol.last_mark_price or ps.entry_price
            if mark > 0 and ps.qty > 0:
                pnl = Decimal(ps.position) * ps.qty * (mark - ps.entry_price)
                unrealized += pnl
                used_margin += (ps.qty * mark) / lev

        wallet = self.portfolio.cash_balance_usdt
        equity = max(Decimal("0"), wallet + unrealized)
        avail = max(Decimal("0"), equity - used_margin)
        return AccountBalanceInfo(
            wallet_balance_usdt=wallet,
            equity_usdt=equity,
            unrealized_pnl_usdt=unrealized,
            available_balance_usdt=avail,
        )

    def fetch_open_positions(self) -> Dict[str, ExchangePositionInfo]:
        out: Dict[str, ExchangePositionInfo] = {}
        links = self.portfolio.symbols.exclude(position=0).select_related("exchange_symbol")
        for ps in links:
            sym = ps.exchange_symbol.symbol
            mark = ps.exchange_symbol.last_mark_price or ps.entry_price
            pnl = Decimal(ps.position) * ps.qty * (mark - ps.entry_price)
            out[sym] = ExchangePositionInfo(
                symbol=sym,
                position_amt=Decimal(ps.position) * ps.qty,
                entry_price=ps.entry_price,
                unrealized_pnl=pnl,
                mark_price=mark,
                liquidation_price=Decimal("0"),
            )
        return out

    def fetch_open_stop_orders(self) -> Dict[str, List[ExchangeStopOrderInfo]]:
        out: Dict[str, List[ExchangeStopOrderInfo]] = {}
        links = self.portfolio.symbols.exclude(position=0).exclude(sl_order_id="").select_related("exchange_symbol")
        for ps in links:
            sym = ps.exchange_symbol.symbol
            out[sym] = [
                ExchangeStopOrderInfo(
                    symbol=sym,
                    order_id=ps.sl_order_id,
                    side="SELL" if ps.position == 1 else "BUY",
                    stop_price=ps.sl_price,
                    qty=ps.qty,
                    status="NEW",
                )
            ]
        return out

    def place_market_order(
        self,
        ex_sym: CryptoExchangeSymbol,
        side: str,
        qty: Decimal,
        reduce_only: bool,
        decision_price: Decimal,
        client_order_id: str,
    ) -> FillResult:
        is_buy = side.upper() == "BUY"
        fill_px = decision_price * (Decimal("1") + PAPER_SLIPPAGE if is_buy else Decimal("1") - PAPER_SLIPPAGE)
        fee = qty * fill_px * PAPER_TAKER_FEE
        return FillResult(
            exchange_order_id=f"paper_{uuid.uuid4().hex[:12]}",
            fill_price=fill_px,
            qty=qty,
            fee_usdt=fee,
            status="filled",
            raw={"simulated": True, "at": timezone.now().isoformat()},
        )

    def place_stop_market(
        self,
        ex_sym: CryptoExchangeSymbol,
        side: str,
        stop_price: Decimal,
        qty: Decimal,
        client_order_id: str,
    ) -> ExchangeStopOrderInfo:
        return ExchangeStopOrderInfo(
            symbol=ex_sym.symbol,
            order_id=f"paper_sl_{uuid.uuid4().hex[:10]}",
            side=side.upper(),
            stop_price=stop_price,
            qty=qty,
            status="NEW",
        )

    def cancel_stop_order(self, symbol: str, order_id: str) -> None:
        return None


def get_execution_adapter(portfolio: CryptoPortfolio) -> BaseExecutionAdapter:
    if portfolio.environment == "paper_live_data":
        return PaperLiveExecutionAdapter(portfolio)
    return BinanceExecutionAdapter(portfolio)
