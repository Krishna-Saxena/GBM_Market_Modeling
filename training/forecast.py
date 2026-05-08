"""
One-month-ahead forecasting using the trained GBM model.

Procedure:
  1. Use the last 6 months of available data to compute fresh mu_t and Sigma_t
     (analytic: Ledoit-Wolf; gradient: re-run EM on recent window).
  2. Use the globally trained C from TrainingResult.
  3. Simulate N paths for 21 trading days.
  4. Extract per-asset [2.5th, 50th, 97.5th] percentile predicted prices.
  5. Return ForecastResult with both normalized and dollar-value prices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from data.dataset import MarketArrays
from model.covariance import BlockDiagonalCovariance, build_groups
from model.gbm import GBMModel
from training.trainer import TrainingConfig, TrainingResult

logger = logging.getLogger(__name__)

_FORECAST_DAYS = 21    # one trading month
_QUANTILES = [0.025, 0.5, 0.975]


@dataclass
class ForecastResult:
    """All output from a one-month-ahead forecast."""
    # Price quantiles in USD  (n_assets × 3)  columns: [low, mid, high]
    price_quantiles: pd.DataFrame         # index=tickers, cols=[p025, p500, p975]
    current_prices: pd.Series            # index=tickers, current (last observed) USD price
    pct_change: pd.DataFrame             # index=tickers, cols=[pct025, pct500, pct975]
    # Per-step quantile paths for charting  (n_steps+1, n_assets, 3)
    price_paths: dict[float, np.ndarray] # quantile -> (n_steps+1, n_assets)
    tickers: list[str]
    metadata: pd.DataFrame               # [ticker, name, sector, industry]
    sigma: BlockDiagonalCovariance       # the Sigma used for forecast (for report vis)
    r_annual: float = 0.05               # annualised risk-free rate (from FRED FedFunds)
    r_t: float = 0.05 / 252.0           # daily risk-free rate = r_annual / 252
    forecast_days: int = _FORECAST_DAYS


class Forecaster:
    def __init__(
        self,
        result: TrainingResult,
        analytic: bool = True,
        n_sim: int = 1000,
        dt: float = 1 / 252,
        train_days: int = 126,
        device: str = "cpu",
    ):
        self.result = result
        self.analytic = analytic
        self.n_sim = n_sim
        self.dt = dt
        self.train_days = train_days
        self.device = torch.device(device)
        self.model = result.model.to(self.device)
        self.model.eval()

    def run(self) -> ForecastResult:
        arrays = self.result.arrays
        tickers = arrays.tickers
        groups = self.result.groups

        # Use the last train_days of data
        recent_prices = arrays.prices[-self.train_days:]       # (train_days, n_assets)
        recent_signals = arrays.signals[-1]                    # (n_assets, n_sig) — last day
        recent_macro = arrays.macro[-1]                        # (n_macro,)
        recent_mask = arrays.mask[-self.train_days:].all(axis=0)  # (n_assets,)

        log_ret = np.log(
            recent_prices[1:] / recent_prices[:-1].clip(1e-10)
        )  # (train_days-1, n_assets)
        log_ret[:, ~recent_mask] = 0.0

        # Estimate mu_t
        mu_np = log_ret.mean(axis=0)
        mu_t = torch.tensor(mu_np, dtype=torch.float32, device=self.device)

        # Estimate Sigma_t
        sigma = BlockDiagonalCovariance.from_analytic(
            log_ret, groups, mask=recent_mask, device=self.device
        )

        # Current prices (last row of prices array)
        current_prices_np = arrays.prices[-1]                  # (n_assets,)
        S0_np = recent_prices[-1]                              # (n_assets,) last observed
        S0_norm = S0_np / S0_np.clip(1e-10)                   # all ones (normalized from last)

        S0 = torch.tensor(S0_norm, dtype=torch.float32, device=self.device)
        X_rolling = torch.tensor(recent_signals, dtype=torch.float32, device=self.device)
        X_macro = torch.tensor(recent_macro, dtype=torch.float32, device=self.device)
        mask = torch.tensor(recent_mask, dtype=torch.bool, device=self.device)

        # FedFunds rate -> daily r_t (also stored in result for options pricing)
        fedfunds_idx = 0
        try:
            fedfunds_idx = arrays.macro_names.index("FedFundsRate")
        except ValueError:
            pass
        fedfunds_pct = float(recent_macro[fedfunds_idx])           # e.g. 5.33 (percent)
        r_annual = fedfunds_pct / 100.0                            # e.g. 0.0533
        r_t_float = r_annual / 252.0                               # daily rate as plain float
        r_t = torch.tensor(r_t_float, dtype=torch.float32, device=self.device)

        logger.info(f"Simulating {self.n_sim} paths for {_FORECAST_DAYS} trading days…")
        with torch.no_grad():
            # Per-step quantile paths for charts
            path_quantiles = self.model.predict_quantile_paths(
                S0, X_rolling, X_macro, mu_t, sigma, r_t,
                n_steps=_FORECAST_DAYS, n_sim=self.n_sim,
                dt=self.dt, quantiles=_QUANTILES, mask=mask,
            )  # dict: q -> (n_steps+1, n_assets)

        # Convert normalized paths back to dollar values
        price_paths_usd: dict[float, np.ndarray] = {}
        for q, path_tensor in path_quantiles.items():
            path_np = path_tensor.cpu().numpy()           # (n_steps+1, n_assets)
            price_paths_usd[q] = path_np * current_prices_np[np.newaxis, :]

        # Final price quantiles
        final_prices = {q: price_paths_usd[q][-1] for q in _QUANTILES}  # (n_assets,) each

        price_q_df = pd.DataFrame({
            "p025": final_prices[0.025],
            "p500": final_prices[0.5],
            "p975": final_prices[0.975],
        }, index=tickers)

        current_s = pd.Series(current_prices_np, index=tickers)

        pct_change_df = pd.DataFrame({
            "pct025": (price_q_df["p025"] / current_s - 1.0) * 100.0,
            "pct500": (price_q_df["p500"] / current_s - 1.0) * 100.0,
            "pct975": (price_q_df["p975"] / current_s - 1.0) * 100.0,
        })

        # Zero out masked assets
        for col in price_q_df.columns:
            price_q_df.loc[np.array(tickers)[~recent_mask], col] = np.nan
        for col in pct_change_df.columns:
            pct_change_df.loc[np.array(tickers)[~recent_mask], col] = np.nan

        return ForecastResult(
            price_quantiles=price_q_df,
            current_prices=current_s,
            pct_change=pct_change_df,
            price_paths=price_paths_usd,
            tickers=tickers,
            metadata=arrays.metadata,
            sigma=sigma,
            r_annual=r_annual,
            r_t=r_t_float,
        )
