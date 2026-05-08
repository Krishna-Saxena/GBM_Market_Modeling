"""
Market dataset construction and windowed data loading.

Builds the canonical 3-D data structure:
    prices     : (n_days, n_assets)         — adjusted close prices
    signals    : (n_days, n_assets, n_sig)  — per-asset derived rolling signals
    macro      : (n_days, n_macro)           — macroeconomic indicators
    mask       : (n_days, n_assets)          — True where asset has valid price

WindowDataset slices rolling 7-month windows (6-month train + 1-month test)
and returns tensors ready for model training / forecasting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.fetcher import DataFetcher
from data.signals import SignalPipeline, default_pipeline
from data.universe import (
    get_equity_universe,
    get_commodity_tickers,
    get_macro_series,
    MACRO_SERIES,
)

logger = logging.getLogger(__name__)

_MIN_COVERAGE = 0.5  # drop assets with < 50% data coverage over full window


@dataclass
class MarketArrays:
    """Aligned, cleaned market data as numpy arrays."""
    prices: np.ndarray          # (n_days, n_assets)  float32
    signals: np.ndarray         # (n_days, n_assets, n_sig) float32
    macro: np.ndarray           # (n_days, n_macro) float32
    mask: np.ndarray            # (n_days, n_assets) bool
    tickers: list[str]          # length n_assets
    macro_names: list[str]      # length n_macro
    signal_names: list[str]     # length n_sig
    dates: pd.DatetimeIndex     # length n_days
    metadata: pd.DataFrame      # [ticker, name, sector, industry]


def build_market_arrays(
    cache_dir: str,
    fred_api_key: str,
    start_date: str,
    end_date: Optional[str] = None,
    pipeline: Optional[SignalPipeline] = None,
) -> MarketArrays:
    """
    Fetch all data, compute signals, align on business days, and return MarketArrays.
    This is the main entry point for the data layer.
    """
    end_date = end_date or date.today().isoformat()
    fetcher = DataFetcher(cache_dir, fred_api_key)
    pipeline = pipeline or default_pipeline()

    # 1. Equity + commodity tickers
    equity_tickers = get_equity_universe()
    commodity_map = get_commodity_tickers()
    all_tickers = equity_tickers + list(commodity_map.values())
    logger.info(f"Fetching prices for {len(all_tickers)} tickers ({len(equity_tickers)} equity, {len(commodity_map)} commodities)…")

    # 2. Fetch prices (Adj Close)
    price_series: dict[str, pd.Series] = {}
    for ticker in all_tickers:
        df = fetcher.fetch_equity(ticker, start_date, end_date)
        if df.empty:
            continue
        col = "Adj Close" if "Adj Close" in df.columns else "Close"
        price_series[ticker] = df[col].rename(ticker)

    if not price_series:
        raise RuntimeError("No price data could be fetched.")

    prices_df = pd.DataFrame(price_series)
    prices_df.index = pd.to_datetime(prices_df.index)
    prices_df = prices_df.sort_index()

    # 3. Align to business day calendar; forward-fill short gaps (≤5 days), leave longer gaps as NaN
    bdays = pd.bdate_range(start=start_date, end=end_date)
    prices_df = prices_df.reindex(bdays)
    prices_df = prices_df.ffill(limit=5)

    # 4. Drop tickers with insufficient coverage
    coverage = prices_df.notna().mean()
    keep = coverage[coverage >= _MIN_COVERAGE].index.tolist()
    prices_df = prices_df[keep]
    logger.info(f"Retained {len(keep)} assets after coverage filter (≥{_MIN_COVERAGE*100:.0f}%).")

    tickers = prices_df.columns.tolist()

    # 5. Build mask (True = valid data)
    mask = prices_df.notna().values  # (n_days, n_assets)

    # Fill remaining NaN with column median (for signal computation only)
    prices_filled = prices_df.copy()
    for col in prices_filled.columns:
        prices_filled[col] = prices_filled[col].fillna(prices_filled[col].median())
    prices_filled = prices_filled.fillna(1.0)

    # 6. Compute rolling signals
    logger.info("Computing rolling signals…")
    signals_arr = pipeline.compute(prices_filled).astype(np.float32)
    # Zero out signals at masked locations
    signals_arr[~mask] = 0.0

    # 7. Fetch macro indicators
    logger.info("Fetching macro indicators from FRED…")
    macro_series_list: list[pd.Series] = []
    macro_names: list[str] = []
    for series_id, label in MACRO_SERIES.items():
        s = fetcher.fetch_macro(series_id, start_date, end_date)
        if s is None or s.empty:
            logger.warning(f"No data for FRED series {series_id}, skipping.")
            continue
        s = s.reindex(bdays).ffill().bfill().fillna(0.0)
        macro_series_list.append(s.rename(label))
        macro_names.append(label)

    macro_df = pd.DataFrame(macro_series_list).T if macro_series_list else pd.DataFrame(index=bdays)
    macro_df = macro_df.reindex(bdays).fillna(0.0)

    # 8. Fetch asset metadata
    metadata = fetcher.fetch_asset_metadata(tickers)

    return MarketArrays(
        prices=prices_filled.values.astype(np.float32),
        signals=signals_arr,
        macro=macro_df.values.astype(np.float32),
        mask=mask,
        tickers=tickers,
        macro_names=macro_names,
        signal_names=pipeline.signal_names,
        dates=bdays,
        metadata=metadata,
    )


class WindowDataset(Dataset):
    """
    PyTorch Dataset yielding rolling (train, test) window pairs.

    Each item is a dict with:
        S_train       : (train_days, n_assets)         — normalized prices (start=1)
        S_test        : (test_days, n_assets)           — normalized prices
        X_rolling     : (n_assets, n_sig)               — rolling signals at last train day
        X_macro       : (n_macro,)                      — macro at last train day
        r_t           : scalar                          — daily risk-free rate (FedFunds/252)
        mask          : (n_assets,)                     — bool, valid assets in window
        S_train_raw   : (train_days, n_assets)          — unnormalized (for analytic estimates)
        window_start  : int                             — index into full date array
    """

    def __init__(
        self,
        arrays: MarketArrays,
        train_days: int,
        test_days: int,
        stride: int,
        fedfunds_idx: Optional[int] = None,
    ):
        self.arrays = arrays
        self.train_days = train_days
        self.test_days = test_days
        self.stride = stride
        self.window_days = train_days + test_days

        # Index of FedFunds in macro array (for r_t)
        self.fedfunds_idx = fedfunds_idx
        if fedfunds_idx is None:
            try:
                self.fedfunds_idx = arrays.macro_names.index("FedFundsRate")
            except ValueError:
                self.fedfunds_idx = 0

        n_days = arrays.prices.shape[0]
        # Valid window start indices
        self.starts = list(range(0, n_days - self.window_days + 1, stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict:
        t0 = self.starts[idx]
        t_mid = t0 + self.train_days
        t_end = t_mid + self.test_days

        prices = self.arrays.prices        # (n_days, n_assets)
        signals = self.arrays.signals      # (n_days, n_assets, n_sig)
        macro = self.arrays.macro          # (n_days, n_macro)
        mask_full = self.arrays.mask       # (n_days, n_assets)

        # Per-asset mask: asset must have valid data throughout the entire window
        window_mask = mask_full[t0:t_end].all(axis=0)  # (n_assets,)

        # Price windows
        S_raw_train = prices[t0:t_mid]    # (train_days, n_assets)
        S_raw_test = prices[t_mid:t_end]  # (test_days, n_assets)

        # Normalize: divide by first train price (per asset)
        S0 = S_raw_train[0:1, :]          # (1, n_assets)
        S0 = np.where(S0 == 0, 1.0, S0)
        S_train = S_raw_train / S0        # (train_days, n_assets)
        S_test = S_raw_test / S0          # (test_days, n_assets)

        # Features at last training day
        X_rolling = signals[t_mid - 1]    # (n_assets, n_sig)
        X_macro = macro[t_mid - 1]        # (n_macro,)

        # Daily risk-free rate: FedFunds (annualized %) -> daily fraction
        fedfunds_pct = float(macro[t_mid - 1, self.fedfunds_idx])
        r_t = fedfunds_pct / 100.0 / 252.0

        return {
            "S_train": torch.tensor(S_train, dtype=torch.float32),
            "S_test": torch.tensor(S_test, dtype=torch.float32),
            "S_train_raw": torch.tensor(S_raw_train, dtype=torch.float32),
            "X_rolling": torch.tensor(X_rolling, dtype=torch.float32),
            "X_macro": torch.tensor(X_macro, dtype=torch.float32),
            "r_t": torch.tensor(r_t, dtype=torch.float32),
            "mask": torch.tensor(window_mask, dtype=torch.bool),
            "S0": torch.tensor(S0[0], dtype=torch.float32),
            "window_start": t0,
        }


def make_window_datasets(
    arrays: MarketArrays,
    train_days: int,
    test_days: int,
    strides: list[int],
) -> dict[int, WindowDataset]:
    """Return one WindowDataset per stride value."""
    return {
        stride: WindowDataset(arrays, train_days, test_days, stride)
        for stride in strides
    }
