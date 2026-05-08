"""
Alpaca paper trading strategy execution.

Strategy (one-time execution):
  1. Sell any held assets whose 97.5th-percentile 1-month forecast < current price.
  2. Reserve 20% of total available cash.
  3. With the remaining 80%, buy assets whose 2.5th-percentile 1-month forecast
     > current price. Allocate cash equally across qualifying assets to maximise
     the number of distinct positions (whole shares only).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetAssetsRequest
from alpaca.trading.enums import OrderSide, TimeInForce, AssetClass

from training.forecast import ForecastResult

logger = logging.getLogger(__name__)


@dataclass
class TradeLog:
    sold: list[dict] = field(default_factory=list)
    bought: list[dict] = field(default_factory=list)
    cash_reserved: float = 0.0
    cash_deployed: float = 0.0
    skipped_sell: list[str] = field(default_factory=list)
    skipped_buy: list[str] = field(default_factory=list)


class AlpacaTrader:
    def __init__(self, api_key: str, api_secret: str, base_url: str):
        self.client = TradingClient(
            api_key=api_key,
            secret_key=api_secret,
            paper=True,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute_strategy(self, forecast: ForecastResult, dry_run: bool = False) -> TradeLog:
        """
        Execute the full sell → reserve → buy cycle.

        Args:
            forecast:  ForecastResult with price quantiles and current prices.
            dry_run:   If True, log orders without submitting them.
        Returns:
            TradeLog summarising all decisions.
        """
        log = TradeLog()
        account = self.client.get_account()
        total_equity = float(account.equity)
        portfolio_value = float(account.portfolio_value)

        positions = self._get_positions()  # ticker -> qty (shares held)
        logger.info(f"Account equity: ${total_equity:,.2f}  |  Positions: {len(positions)}")

        # ---- Step 1: Sell losers ----------------------------------------
        for ticker, qty in positions.items():
            if ticker not in forecast.price_quantiles.index:
                continue
            p975 = forecast.price_quantiles.loc[ticker, "p975"]
            current = forecast.current_prices.get(ticker, float("nan"))
            if pd.isna(p975) or pd.isna(current):
                log.skipped_sell.append(ticker)
                continue

            if p975 < current:
                logger.info(f"SELL {qty} × {ticker}  (p97.5=${p975:.2f} < current=${current:.2f})")
                if not dry_run:
                    self._place_order(ticker, qty, OrderSide.SELL)
                log.sold.append({"ticker": ticker, "qty": qty,
                                 "current": current, "p975": p975})

        # Re-fetch cash after sells settle (in paper trading this is near-instant)
        account = self.client.get_account()
        available_cash = float(account.cash)
        logger.info(f"Available cash after sells: ${available_cash:,.2f}")

        # ---- Step 2: Reserve 20% ----------------------------------------
        reserve = available_cash * 0.20
        deployable = available_cash * 0.80
        log.cash_reserved = reserve
        logger.info(f"Reserved: ${reserve:,.2f}  |  Deployable: ${deployable:,.2f}")

        # ---- Step 3: Buy winners ----------------------------------------
        buy_candidates = self._identify_buys(forecast)
        logger.info(f"Buy candidates (p2.5 > current): {len(buy_candidates)} assets")

        if not buy_candidates:
            logger.info("No qualifying assets to buy.")
            return log

        # Equal allocation across all candidates, buy whole shares
        allocation_per_asset = deployable / len(buy_candidates)
        actual_deployed = 0.0

        for ticker, current_price in buy_candidates.items():
            if current_price <= 0:
                log.skipped_buy.append(ticker)
                continue
            max_shares = math.floor(allocation_per_asset / current_price)
            if max_shares < 1:
                log.skipped_buy.append(ticker)
                logger.debug(f"  {ticker}: ${current_price:.2f} > allocation ${allocation_per_asset:.2f}, skip")
                continue
            cost = max_shares * current_price
            logger.info(f"BUY {max_shares} × {ticker} @ ~${current_price:.2f} = ${cost:,.2f}")
            if not dry_run:
                self._place_order(ticker, max_shares, OrderSide.BUY)
            log.bought.append({
                "ticker": ticker, "qty": max_shares,
                "current": current_price, "cost": cost,
            })
            actual_deployed += cost

        log.cash_deployed = actual_deployed
        logger.info(
            f"Strategy complete. Sold {len(log.sold)}, bought {len(log.bought)}, "
            f"deployed ${actual_deployed:,.2f}, reserved ${reserve:,.2f}."
        )
        return log

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_positions(self) -> dict[str, float]:
        """Return current positions as {ticker: qty}."""
        positions = self.client.get_all_positions()
        return {p.symbol: float(p.qty) for p in positions}

    def _identify_buys(self, forecast: ForecastResult) -> dict[str, float]:
        """Return {ticker: current_price} for assets where p2.5 > current price."""
        candidates: dict[str, float] = {}
        for ticker in forecast.tickers:
            if ticker not in forecast.price_quantiles.index:
                continue
            p025 = forecast.price_quantiles.loc[ticker, "p025"]
            current = forecast.current_prices.get(ticker, float("nan"))
            if pd.isna(p025) or pd.isna(current) or current <= 0:
                continue
            if p025 > current:
                candidates[ticker] = float(current)
        return candidates

    def _place_order(self, ticker: str, qty: float, side: OrderSide) -> None:
        try:
            req = MarketOrderRequest(
                symbol=ticker,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
            order = self.client.submit_order(req)
            logger.info(f"  Order submitted: {order.id} — {side.value} {qty} {ticker}")
        except Exception as e:
            logger.error(f"  Order failed for {ticker}: {e}")

    def get_portfolio_summary(self) -> dict:
        """Return a human-readable portfolio snapshot."""
        account = self.client.get_account()
        positions = self.client.get_all_positions()
        return {
            "equity": float(account.equity),
            "cash": float(account.cash),
            "portfolio_value": float(account.portfolio_value),
            "n_positions": len(positions),
            "positions": [
                {"ticker": p.symbol, "qty": float(p.qty),
                 "market_value": float(p.market_value),
                 "unrealized_pl": float(p.unrealized_pl)}
                for p in positions
            ],
        }
