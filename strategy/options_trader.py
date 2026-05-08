"""
Options trading strategy — independent of the stock strategy.

Runs against Alpaca paper trading using the same GBM forecast (ForecastResult)
that was produced from the full trained model.

Two sub-strategies
──────────────────
Protective puts
    For each stock we currently hold with ≥ 100 shares, if the model's 97.5th-
    percentile 1-month price forecast is below the current price (bearish signal),
    buy floor(shares / 100) put contracts.

    Strike selection  : available strike closest to p50 (median forecast price).
    Expiry            : nearest standard monthly expiration ≥ 21 calendar days out.

Calls (diversity-maximising)
    For every stock in the forecast universe where p2.5 > current price (i.e.,
    the lower bound of our 95% CI is already above current), buy 1 call contract.
    Strike selection  : among qualifying strikes where p2.5 > strike, maximise
                        delta × (p50 − strike) − ask_price  (per-share expected
                        profit net of premium).
    Expiry            : same monthly expiration as puts.
    Ordering          : ranked by expected profit; fill budget greedily so we
                        maximise the number of distinct positions.

Delta calculation
─────────────────
We use Black-Scholes delta with our model's own Sigma_t volatility estimates
(consistent with the "use the same model" requirement).  Annualised vol for
asset i = sqrt(Sigma_t[i,i]) × sqrt(252).

Cash envelope
─────────────
Fully independent from the stock strategy.
    Total options cash  = available_account_cash × OPTIONS_CASH_FRACTION
    Reserve             = total × RESERVE_FRACTION   (20 %)
    Deployable          = total × (1 − RESERVE_FRACTION)
    Put budget          = deployable × PUT_CASH_FRACTION
    Call budget         = deployable × (1 − PUT_CASH_FRACTION)

NOTE: Alpaca paper-trading options require options-trading permissions to be
enabled on your paper account.  Visit alpaca.markets → paper account settings
to enable them if you see permission errors.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOptionContractsRequest, MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, ContractType
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import OptionSnapshotRequest

from training.forecast import ForecastResult

logger = logging.getLogger(__name__)

_TRADING_DAYS_PER_YEAR = 252
_MIN_EXPIRY_CALENDAR_DAYS = 21
_MAX_EXPIRY_SEARCH_DAYS = 120    # search window for available expirations
_API_BATCH_SIZE = 50             # symbols per Alpaca API call


# ---------------------------------------------------------------------------
# Black-Scholes delta
# ---------------------------------------------------------------------------

def bs_delta(
    S: float, K: float, r: float, sigma: float, T: float, is_call: bool
) -> float:
    """
    Black-Scholes delta computed with our model's volatility.

    Args:
        S      : current underlying price
        K      : strike price
        r      : annualised risk-free rate (decimal, e.g. 0.05)
        sigma  : annualised volatility (decimal, e.g. 0.25)
        T      : time to expiration in years
        is_call: True → call delta ∈ [0,1];  False → put delta ∈ [-1,0]
    """
    if T <= 1e-6 or sigma <= 1e-6 or S <= 0 or K <= 0:
        return 0.0
    try:
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        return float(stats.norm.cdf(d1)) if is_call else float(stats.norm.cdf(d1) - 1.0)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class OptionOrder:
    ticker: str
    contract_symbol: str
    option_type: str          # "call" or "put"
    strike: float
    expiry: date
    n_contracts: int
    ask_price: float          # per-share premium
    total_cost: float         # ask × 100 × n_contracts
    bs_delta: float           # our-model delta
    expected_profit: float    # scoring metric (calls only)


@dataclass
class OptionsTradeLog:
    puts_bought: list[OptionOrder] = field(default_factory=list)
    calls_bought: list[OptionOrder] = field(default_factory=list)
    puts_skipped: list[str] = field(default_factory=list)
    calls_skipped: list[str] = field(default_factory=list)
    put_budget: float = 0.0
    call_budget: float = 0.0
    put_cash_used: float = 0.0
    call_cash_used: float = 0.0
    cash_reserved: float = 0.0


# ---------------------------------------------------------------------------
# OptionsTrader
# ---------------------------------------------------------------------------

class OptionsTrader:

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        base_url: str,
        options_cash_fraction: float = 0.15,
        put_cash_fraction: float = 0.50,
        reserve_fraction: float = 0.20,
    ):
        self.trading = TradingClient(
            api_key=api_key, secret_key=api_secret, paper=True
        )
        self.market_data = OptionHistoricalDataClient(
            api_key=api_key, secret_key=api_secret
        )
        self.options_cash_fraction = options_cash_fraction
        self.put_cash_fraction = put_cash_fraction
        self.reserve_fraction = reserve_fraction

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def execute_strategy(
        self,
        forecast: ForecastResult,
        dry_run: bool = False,
    ) -> OptionsTradeLog:
        """
        Run both protective-put and call sub-strategies.

        Args:
            forecast : ForecastResult from Forecaster.run()
            dry_run  : if True, log decisions without submitting orders
        Returns:
            OptionsTradeLog
        """
        log = OptionsTradeLog()

        # Budget
        account = self.trading.get_account()
        available_cash = float(account.cash)
        options_budget = available_cash * self.options_cash_fraction
        reserved = options_budget * self.reserve_fraction
        deployable = options_budget * (1.0 - self.reserve_fraction)
        put_budget = deployable * self.put_cash_fraction
        call_budget = deployable * (1.0 - self.put_cash_fraction)

        log.put_budget = put_budget
        log.call_budget = call_budget
        log.cash_reserved = reserved

        logger.info(
            f"Options envelope: ${options_budget:,.2f} "
            f"(put budget=${put_budget:,.2f}, call budget=${call_budget:,.2f}, "
            f"reserved=${reserved:,.2f})"
        )

        # Per-asset annual volatilities from our model's Sigma_t
        asset_stds_daily = forecast.sigma.get_asset_daily_stds(forecast.tickers)
        asset_sigma_annual: dict[str, float] = {
            t: v * math.sqrt(_TRADING_DAYS_PER_YEAR)
            for t, v in asset_stds_daily.items()
        }

        # Annualised risk-free rate derived from the daily r_t stored on the forecast
        # (r_t is the canonical value; r_annual = r_t × 252 for Black-Scholes)
        r = forecast.r_t * _TRADING_DAYS_PER_YEAR

        # Nearest standard monthly expiry ≥ 21 calendar days out
        expiry = self._nearest_monthly_expiry()
        T = max((expiry - date.today()).days / 365.0, 1e-6)
        logger.info(f"Target expiry: {expiry}  (T={T:.4f} yrs)")

        # Run sub-strategies
        log = self._run_puts(log, forecast, asset_sigma_annual, r, T, expiry, put_budget, dry_run)
        log = self._run_calls(log, forecast, asset_sigma_annual, r, T, expiry, call_budget, dry_run)

        logger.info(
            f"Options strategy complete. "
            f"Puts: {len(log.puts_bought)} bought / {len(log.puts_skipped)} skipped, "
            f"${log.put_cash_used:,.2f} deployed. "
            f"Calls: {len(log.calls_bought)} bought / {len(log.calls_skipped)} skipped, "
            f"${log.call_cash_used:,.2f} deployed."
        )
        return log

    # ------------------------------------------------------------------
    # Protective puts
    # ------------------------------------------------------------------

    def _run_puts(
        self, log, forecast, asset_sigma_annual, r, T, expiry, budget, dry_run
    ) -> OptionsTradeLog:
        """
        For each held position ≥ 100 shares that our model predicts to fall
        (p97.5 < current), buy floor(shares/100) puts at the strike closest to p50.
        """
        positions = {p.symbol: float(p.qty) for p in self.trading.get_all_positions()}

        candidates = []
        for ticker, shares in positions.items():
            if shares < 100.0:
                continue
            pq = forecast.price_quantiles
            if ticker not in pq.index:
                continue
            p975 = pq.loc[ticker, "p975"]
            p500 = pq.loc[ticker, "p500"]
            current = forecast.current_prices.get(ticker, float("nan"))
            if any(np.isnan(v) for v in [p975, p500, current]):
                continue
            if p975 >= current:
                continue          # model is NOT bearish enough; skip

            candidates.append({
                "ticker": ticker,
                "shares": shares,
                "n_contracts": int(math.floor(shares / 100.0)),
                "p50": float(p500),
                "current": float(current),
                "sigma_annual": asset_sigma_annual.get(ticker, 0.20),
            })

        if not candidates:
            logger.info("No qualifying candidates for protective puts.")
            return log

        logger.info(f"Protective put candidates: {len(candidates)}")
        symbols = [c["ticker"] for c in candidates]

        # Fetch option chains
        chains = self._get_option_chains(symbols, expiry, ContractType.PUT)
        snapshots = self._get_snapshots(
            [c.symbol for cs in chains.values() for c in cs]
        )

        # Select best put per candidate
        orders: list[OptionOrder] = []
        for cand in candidates:
            order = self._best_put(cand, chains.get(cand["ticker"], []),
                                   snapshots, r, T, expiry)
            if order is None:
                logger.debug(f"  {cand['ticker']}: no valid put found")
                log.puts_skipped.append(cand["ticker"])
            else:
                orders.append(order)

        # Prioritise by "protection value" = n_contracts × 100 × (current − p50)
        # if total cost exceeds budget; drop lowest-value positions first
        orders = self._trim_to_budget(
            orders,
            budget,
            priority_key=lambda o: o.n_contracts * 100 * (
                forecast.current_prices.get(o.ticker, 0) - o.strike
            ),
        )

        # Submit
        cash_used = 0.0
        for order in orders:
            logger.info(
                f"PUT {order.n_contracts}× {order.contract_symbol}  "
                f"strike=${order.strike:.2f}  exp={order.expiry}  "
                f"ask/share=${order.ask_price:.2f}  total=${order.total_cost:,.2f}  "
                f"BS-delta={order.bs_delta:.3f}"
            )
            if not dry_run:
                self._place_order(order.contract_symbol, order.n_contracts, OrderSide.BUY)
            log.puts_bought.append(order)
            cash_used += order.total_cost

        log.put_cash_used = cash_used
        return log

    def _best_put(
        self,
        cand: dict,
        contracts: list,
        snapshots: dict,
        r: float,
        T: float,
        expiry: date,
    ) -> Optional[OptionOrder]:
        """Return the put contract whose strike is closest to cand['p50']."""
        best: Optional[OptionOrder] = None
        best_distance = float("inf")

        for contract in contracts:
            strike = float(contract.strike_price)
            ask = self._ask_price(snapshots.get(contract.symbol))
            if ask is None or ask <= 0:
                continue

            distance = abs(strike - cand["p50"])
            if distance < best_distance:
                best_distance = distance
                delta = bs_delta(
                    cand["current"], strike, r, cand["sigma_annual"], T, is_call=False
                )
                n = cand["n_contracts"]
                best = OptionOrder(
                    ticker=cand["ticker"],
                    contract_symbol=contract.symbol,
                    option_type="put",
                    strike=strike,
                    expiry=expiry,
                    n_contracts=n,
                    ask_price=ask,
                    total_cost=n * 100.0 * ask,
                    bs_delta=delta,
                    expected_profit=0.0,      # not used for put ranking
                )

        return best

    # ------------------------------------------------------------------
    # Calls — diversity-maximising
    # ------------------------------------------------------------------

    def _run_calls(
        self, log, forecast, asset_sigma_annual, r, T, expiry, budget, dry_run
    ) -> OptionsTradeLog:
        """
        For every forecasted stock where p2.5 > current price, attempt to buy
        1 call contract.  Strike chosen to maximise delta × (p50 − strike) − ask.
        Positions ranked by expected profit; fill budget greedily.
        """
        # Qualify: p2.5 > current price
        qualifying = []
        for ticker in forecast.tickers:
            pq = forecast.price_quantiles
            if ticker not in pq.index:
                continue
            p025 = pq.loc[ticker, "p025"]
            current = forecast.current_prices.get(ticker, float("nan"))
            if np.isnan(p025) or np.isnan(current) or current <= 0:
                continue
            if float(p025) > float(current):
                qualifying.append(ticker)

        logger.info(f"Call candidates (p2.5 > current): {len(qualifying)}")
        if not qualifying:
            return log

        chains = self._get_option_chains(qualifying, expiry, ContractType.CALL)
        snapshots = self._get_snapshots(
            [c.symbol for cs in chains.values() for c in cs]
        )

        # Score each ticker, keep best contract
        scored: list[OptionOrder] = []
        for ticker in qualifying:
            pq = forecast.price_quantiles
            p025 = float(pq.loc[ticker, "p025"])
            p500 = float(pq.loc[ticker, "p500"])
            current = float(forecast.current_prices[ticker])
            sigma_annual = asset_sigma_annual.get(ticker, 0.20)

            order = self._best_call(
                ticker, p025, p500, current, sigma_annual,
                chains.get(ticker, []), snapshots, r, T, expiry
            )
            if order is None:
                log.calls_skipped.append(ticker)
            else:
                scored.append(order)

        # Sort by expected profit descending; fill budget with 1 contract each
        scored.sort(key=lambda o: o.expected_profit, reverse=True)

        cash_used = 0.0
        for order in scored:
            if cash_used + order.total_cost > budget:
                log.calls_skipped.append(order.ticker)
                continue
            logger.info(
                f"CALL 1× {order.contract_symbol}  "
                f"strike=${order.strike:.2f}  exp={order.expiry}  "
                f"ask/share=${order.ask_price:.2f}  total=${order.total_cost:,.2f}  "
                f"BS-delta={order.bs_delta:.3f}  exp-profit/contract=${order.expected_profit:.2f}"
            )
            if not dry_run:
                self._place_order(order.contract_symbol, 1, OrderSide.BUY)
            log.calls_bought.append(order)
            cash_used += order.total_cost

        log.call_cash_used = cash_used
        return log

    def _best_call(
        self,
        ticker: str,
        p025: float,
        p500: float,
        current: float,
        sigma_annual: float,
        contracts: list,
        snapshots: dict,
        r: float,
        T: float,
        expiry: date,
    ) -> Optional[OptionOrder]:
        """
        Among contracts where p2.5 > strike, pick the one that maximises
        delta × (p50 − strike) − ask  (per-share expected profit net of premium).
        Only return an order if the score is positive (i.e., premium is justified).
        """
        best: Optional[OptionOrder] = None
        best_score = float("-inf")

        for contract in contracts:
            strike = float(contract.strike_price)
            if p025 <= strike:
                continue      # qualifying condition: p2.5 must exceed strike

            ask = self._ask_price(snapshots.get(contract.symbol))
            if ask is None or ask <= 0:
                continue

            delta = bs_delta(current, strike, r, sigma_annual, T, is_call=True)
            expected_gain = max(0.0, p500 - strike)
            score = delta * expected_gain - ask          # per-share net expected profit

            if score > best_score:
                best_score = score
                best = OptionOrder(
                    ticker=ticker,
                    contract_symbol=contract.symbol,
                    option_type="call",
                    strike=strike,
                    expiry=expiry,
                    n_contracts=1,
                    ask_price=ask,
                    total_cost=ask * 100.0,
                    bs_delta=delta,
                    expected_profit=score * 100.0,   # per contract (100 shares)
                )

        # Only return if the best contract has positive expected profit
        return best if best is not None and best_score > 0 else None

    # ------------------------------------------------------------------
    # Alpaca API helpers
    # ------------------------------------------------------------------

    def _get_option_chains(
        self,
        symbols: list[str],
        expiry: date,
        option_type: ContractType,
    ) -> dict[str, list]:
        """
        Fetch available option contracts for each symbol.
        Queries the window [expiry, expiry + 7 days] so monthly expirations
        are included even if our computed 3rd-Friday date is off by a day or two.
        Returns {underlying_symbol: [OptionContract, ...]}.
        """
        result: dict[str, list] = {s: [] for s in symbols}
        expiry_lo = expiry - timedelta(days=3)
        expiry_hi = expiry + timedelta(days=7)

        for i in range(0, len(symbols), _API_BATCH_SIZE):
            batch = symbols[i: i + _API_BATCH_SIZE]
            try:
                req = GetOptionContractsRequest(
                    underlying_symbols=batch,
                    expiration_date_gte=expiry_lo,
                    expiration_date_lte=expiry_hi,
                    type=option_type,
                    limit=1000,
                )
                response = self.trading.get_option_contracts(req)
                contracts = (
                    response.option_contracts
                    if hasattr(response, "option_contracts")
                    else (response or [])
                )
                for c in contracts:
                    sym = c.underlying_symbol
                    if sym in result:
                        result[sym].append(c)
            except Exception as e:
                logger.warning(
                    f"Failed to fetch {option_type.value} chains "
                    f"for batch {batch[:3]}…: {e}"
                )

        fetched = sum(len(v) for v in result.values())
        logger.info(f"Fetched {fetched} {option_type.value} contracts across {len(symbols)} symbols.")
        return result

    def _get_snapshots(self, contract_symbols: list[str]) -> dict:
        """Fetch current market snapshots (ask price, greeks) for option contracts."""
        snapshots: dict = {}
        if not contract_symbols:
            return snapshots

        for i in range(0, len(contract_symbols), _API_BATCH_SIZE):
            batch = contract_symbols[i: i + _API_BATCH_SIZE]
            try:
                req = OptionSnapshotRequest(symbol_or_symbols=batch)
                snaps = self.market_data.get_option_snapshot(req)
                if snaps:
                    snapshots.update(snaps)
            except Exception as e:
                logger.warning(f"Failed to fetch snapshots for batch: {e}")

        return snapshots

    def _place_order(self, symbol: str, qty: int, side: OrderSide) -> None:
        try:
            req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
            order = self.trading.submit_order(req)
            logger.info(f"  Order submitted: {order.id} — {side.value} {qty}× {symbol}")
        except Exception as e:
            logger.error(f"  Order failed for {symbol}: {e}")

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _nearest_monthly_expiry() -> date:
        """
        Return the nearest standard monthly options expiration (3rd Friday of
        the month) that is at least _MIN_EXPIRY_CALENDAR_DAYS from today.
        Searches forward up to _MAX_EXPIRY_SEARCH_DAYS days.
        """
        today = date.today()
        min_date = today + timedelta(days=_MIN_EXPIRY_CALENDAR_DAYS)

        for month_offset in range(7):
            year = today.year + (today.month + month_offset - 1) // 12
            month = (today.month + month_offset - 1) % 12 + 1
            candidate = OptionsTrader._third_friday(year, month)
            if candidate >= min_date:
                return candidate

        return min_date + timedelta(days=7)    # safety fallback

    @staticmethod
    def _third_friday(year: int, month: int) -> date:
        """The 3rd Friday of (year, month)."""
        first = date(year, month, 1)
        days_until_friday = (4 - first.weekday()) % 7    # Friday = weekday 4
        first_friday = first + timedelta(days=days_until_friday)
        return first_friday + timedelta(weeks=2)

    @staticmethod
    def _ask_price(snapshot) -> Optional[float]:
        """
        Extract the ask price from an OptionSnapshot.
        Falls back to latest trade price if no quote is available.
        """
        if snapshot is None:
            return None
        # Try latest_quote (camelCase and snake_case both seen in alpaca-py versions)
        for attr in ("latest_quote", "latestQuote"):
            q = getattr(snapshot, attr, None)
            if q is not None:
                for price_attr in ("ask_price", "ap"):
                    v = getattr(q, price_attr, None)
                    if v is not None:
                        try:
                            return float(v)
                        except (ValueError, TypeError):
                            pass
        # Fall back to latest trade price
        for attr in ("latest_trade", "latestTrade"):
            t = getattr(snapshot, attr, None)
            if t is not None:
                for price_attr in ("price", "p"):
                    v = getattr(t, price_attr, None)
                    if v is not None:
                        try:
                            return float(v)
                        except (ValueError, TypeError):
                            pass
        return None

    @staticmethod
    def _trim_to_budget(
        orders: list[OptionOrder],
        budget: float,
        priority_key,
    ) -> list[OptionOrder]:
        """
        If the total cost of all orders exceeds budget, drop orders with the
        lowest priority score until we're within budget.
        """
        total = sum(o.total_cost for o in orders)
        if total <= budget:
            return orders

        # Sort ascending by priority so we drop the least important first
        orders_sorted = sorted(orders, key=priority_key)
        while total > budget and orders_sorted:
            dropped = orders_sorted.pop(0)
            total -= dropped.total_cost
            logger.debug(
                f"  Over-budget: dropped {dropped.ticker} put "
                f"(cost=${dropped.total_cost:,.2f}, priority={priority_key(dropped):.2f})"
            )
        return orders_sorted

    def get_portfolio_summary(self) -> dict:
        account = self.trading.get_account()
        positions = self.trading.get_all_positions()
        return {
            "equity": float(account.equity),
            "cash": float(account.cash),
            "portfolio_value": float(account.portfolio_value),
            "n_positions": len(positions),
        }
