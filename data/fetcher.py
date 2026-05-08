"""
Cached data fetching from yfinance (equities/commodities) and FRED (macro).

Cache strategy:
  - One Parquet file per ticker/series under CACHE_DIR/prices/ and CACHE_DIR/macro/.
  - Each file stores all historical data plus a 'fetched_at' metadata column.
  - On load, we check the latest date in cache. If it's behind today we fetch
    only the missing tail from the source and append, then resave.
  - Metadata (sector, industry, name) stored in CACHE_DIR/metadata.parquet.
"""

import os
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
from fredapi import Fred

logger = logging.getLogger(__name__)

_PRICE_COLS = ["Open", "High", "Low", "Close", "Volume", "Adj Close"]


class DataFetcher:
    def __init__(self, cache_dir: str, fred_api_key: str):
        self.cache_dir = Path(cache_dir)
        self.prices_dir = self.cache_dir / "prices"
        self.macro_dir = self.cache_dir / "macro"
        self.prices_dir.mkdir(parents=True, exist_ok=True)
        self.macro_dir.mkdir(parents=True, exist_ok=True)
        self.fred = Fred(api_key=fred_api_key)
        self._metadata_cache: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_equity(
        self, ticker: str, start: str, end: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Return OHLCV + Adj Close for ticker between start and end (inclusive).
        Loads from cache; fetches only missing dates from yfinance.
        Returns empty DataFrame if ticker has no data.
        """
        end = end or date.today().isoformat()
        cache_path = self.prices_dir / f"{ticker.replace('/', '_')}.parquet"
        cached = self._load_parquet(cache_path)

        if cached is not None and not cached.empty:
            last_cached = cached.index.max().date()
            end_date = date.fromisoformat(end)
            if last_cached >= end_date - timedelta(days=1):
                return self._slice(cached, start, end)
            fetch_start = (last_cached + timedelta(days=1)).isoformat()
        else:
            cached = None
            fetch_start = start

        new_data = self._yf_download(ticker, fetch_start, end)
        if new_data is not None and not new_data.empty:
            if cached is not None:
                combined = pd.concat([cached, new_data])
                combined = combined[~combined.index.duplicated(keep="last")]
                combined.sort_index(inplace=True)
            else:
                combined = new_data
            combined["fetched_at"] = datetime.utcnow().isoformat()
            self._save_parquet(combined, cache_path)
            return self._slice(combined, start, end)

        return self._slice(cached, start, end) if cached is not None else pd.DataFrame()

    def fetch_macro(
        self, series_id: str, start: str, end: Optional[str] = None
    ) -> pd.Series:
        """
        Return a daily-indexed Series for a FRED series.
        Monthly/quarterly data is forward-filled to daily.
        """
        end = end or date.today().isoformat()
        cache_path = self.macro_dir / f"{series_id}.parquet"
        cached_df = self._load_parquet(cache_path)

        if cached_df is not None and not cached_df.empty:
            last_cached = cached_df.index.max().date()
            end_date = date.fromisoformat(end)
            if last_cached >= end_date - timedelta(days=1):
                return self._slice_series(cached_df["value"], start, end)
            fetch_start = (last_cached + timedelta(days=1)).isoformat()
        else:
            cached_df = None
            fetch_start = start

        try:
            new_series = self.fred.get_series(series_id, observation_start=fetch_start, observation_end=end)
        except Exception as e:
            logger.warning(f"FRED fetch failed for {series_id}: {e}")
            if cached_df is not None:
                return self._slice_series(cached_df["value"], start, end)
            return pd.Series(dtype=float)

        if new_series is not None and not new_series.empty:
            new_series.index = pd.to_datetime(new_series.index)
            new_df = pd.DataFrame({"value": new_series})
            if cached_df is not None:
                combined_df = pd.concat([cached_df[["value"]], new_df])
                combined_df = combined_df[~combined_df.index.duplicated(keep="last")]
                combined_df.sort_index(inplace=True)
            else:
                combined_df = new_df
            combined_df["fetched_at"] = datetime.utcnow().isoformat()
            self._save_parquet(combined_df, cache_path)
            series = combined_df["value"]
        else:
            series = cached_df["value"] if cached_df is not None else pd.Series(dtype=float)

        series = self._to_daily(series, start, end)
        return series

    def fetch_asset_metadata(self, tickers: list[str]) -> pd.DataFrame:
        """
        Return DataFrame with columns [ticker, name, sector, industry]
        for each ticker. Uses yfinance Ticker.info, cached in metadata.parquet.
        """
        meta_path = self.cache_dir / "metadata.parquet"
        cached_meta = self._load_parquet(meta_path)
        if cached_meta is not None and not cached_meta.empty:
            existing = set(cached_meta["ticker"].tolist())
        else:
            cached_meta = pd.DataFrame()
            existing = set()

        to_fetch = [t for t in tickers if t not in existing]
        rows = []
        for ticker in to_fetch:
            try:
                info = yf.Ticker(ticker).info
                rows.append({
                    "ticker": ticker,
                    "name": info.get("longName", ticker),
                    "sector": info.get("sector", "Unknown"),
                    "industry": info.get("industry", "Unknown"),
                    "fetched_at": datetime.utcnow().isoformat(),
                })
            except Exception as e:
                logger.debug(f"Could not fetch metadata for {ticker}: {e}")
                rows.append({
                    "ticker": ticker,
                    "name": ticker,
                    "sector": "Unknown",
                    "industry": "Unknown",
                    "fetched_at": datetime.utcnow().isoformat(),
                })

        if rows:
            new_meta = pd.DataFrame(rows)
            if not cached_meta.empty:
                combined = pd.concat([cached_meta, new_meta], ignore_index=True)
                combined = combined.drop_duplicates(subset="ticker", keep="last")
            else:
                combined = new_meta
            self._save_parquet(combined.reset_index(drop=True), meta_path)
            return combined[combined["ticker"].isin(tickers)].reset_index(drop=True)

        return cached_meta[cached_meta["ticker"].isin(tickers)].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _yf_download(self, ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
            if df.empty:
                return None
            # yfinance may return MultiIndex columns for single ticker; flatten
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df.index = pd.to_datetime(df.index)
            df = df[[c for c in _PRICE_COLS if c in df.columns]]
            return df
        except Exception as e:
            logger.warning(f"yfinance download failed for {ticker}: {e}")
            return None

    def _to_daily(self, series: pd.Series, start: str, end: str) -> pd.Series:
        """Reindex to daily business days and forward-fill missing values."""
        all_days = pd.bdate_range(start=start, end=end)
        series = series.reindex(all_days.union(series.index)).sort_index()
        series = series.ffill().bfill()
        return series.reindex(all_days)

    @staticmethod
    def _load_parquet(path: Path) -> Optional[pd.DataFrame]:
        if path.exists():
            try:
                df = pd.read_parquet(path)
                df.index = pd.to_datetime(df.index)
                return df
            except Exception as e:
                logger.warning(f"Failed to read cache at {path}: {e}")
        return None

    @staticmethod
    def _save_parquet(df: pd.DataFrame, path: Path) -> None:
        try:
            df.to_parquet(path, index=True)
        except Exception as e:
            logger.warning(f"Failed to write cache at {path}: {e}")

    @staticmethod
    def _slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        return df.loc[mask].copy()

    @staticmethod
    def _slice_series(s: pd.Series, start: str, end: str) -> pd.Series:
        if s is None or s.empty:
            return pd.Series(dtype=float)
        mask = (s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))
        return s.loc[mask].copy()
