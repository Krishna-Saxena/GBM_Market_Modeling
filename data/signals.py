"""
Modular derived signal computation.

Each signal class implements:
  compute(prices: pd.DataFrame) -> np.ndarray  shape (n_days, n_assets, n_out)
  names -> list[str]

SignalPipeline concatenates multiple signals along the last axis.

All signals operate on log returns internally and produce normalized outputs
suitable for use as features in the GBM drift term.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Sequence


class SignalBase(ABC):
    @abstractmethod
    def compute(self, prices: pd.DataFrame) -> np.ndarray:
        """
        Args:
            prices: DataFrame of shape (n_days, n_assets) with adjusted close prices.
        Returns:
            Array of shape (n_days, n_assets, n_out).
        """

    @property
    @abstractmethod
    def names(self) -> list[str]:
        """Human-readable names for each output channel."""


class RollingReturnMean(SignalBase):
    """Rolling mean of log returns over multiple window lengths."""

    def __init__(self, windows: Sequence[int] = (7, 14, 30, 60)):
        self._windows = list(windows)

    @property
    def names(self) -> list[str]:
        return [f"roll_mean_{w}d" for w in self._windows]

    def compute(self, prices: pd.DataFrame) -> np.ndarray:
        log_ret = np.log(prices / prices.shift(1))  # (n_days, n_assets)
        out = np.stack(
            [log_ret.rolling(w, min_periods=1).mean().fillna(0.0).values
             for w in self._windows],
            axis=-1,
        )  # (n_days, n_assets, len(windows))
        return out


class RollingReturnVar(SignalBase):
    """Rolling variance of log returns over multiple window lengths."""

    def __init__(self, windows: Sequence[int] = (7, 14, 30, 60)):
        self._windows = list(windows)

    @property
    def names(self) -> list[str]:
        return [f"roll_var_{w}d" for w in self._windows]

    def compute(self, prices: pd.DataFrame) -> np.ndarray:
        log_ret = np.log(prices / prices.shift(1))
        out = np.stack(
            [log_ret.rolling(w, min_periods=2).var().fillna(0.0).values
             for w in self._windows],
            axis=-1,
        )
        return out


class RollingReturnSkew(SignalBase):
    """Rolling skewness of log returns — optional momentum-quality signal."""

    def __init__(self, windows: Sequence[int] = (30, 60)):
        self._windows = list(windows)

    @property
    def names(self) -> list[str]:
        return [f"roll_skew_{w}d" for w in self._windows]

    def compute(self, prices: pd.DataFrame) -> np.ndarray:
        log_ret = np.log(prices / prices.shift(1))
        out = np.stack(
            [log_ret.rolling(w, min_periods=3).skew().fillna(0.0).values
             for w in self._windows],
            axis=-1,
        )
        return out


class PriceRelativeToMA(SignalBase):
    """Current price divided by rolling mean price (momentum / mean-reversion signal)."""

    def __init__(self, windows: Sequence[int] = (7, 14, 30, 60)):
        self._windows = list(windows)

    @property
    def names(self) -> list[str]:
        return [f"price_rel_ma_{w}d" for w in self._windows]

    def compute(self, prices: pd.DataFrame) -> np.ndarray:
        out = np.stack(
            [(prices / prices.rolling(w, min_periods=1).mean()).fillna(1.0).values
             for w in self._windows],
            axis=-1,
        )
        return out


class SignalPipeline:
    """
    Chains multiple SignalBase instances and concatenates their outputs.

    Usage:
        pipeline = SignalPipeline([RollingReturnMean(), RollingReturnVar()])
        X = pipeline.compute(prices)  # (n_days, n_assets, n_signals)
    """

    def __init__(self, signals: list[SignalBase]):
        self._signals = signals

    @property
    def n_signals(self) -> int:
        return sum(len(s.names) for s in self._signals)

    @property
    def signal_names(self) -> list[str]:
        names: list[str] = []
        for s in self._signals:
            names.extend(s.names)
        return names

    def compute(self, prices: pd.DataFrame) -> np.ndarray:
        parts = [s.compute(prices) for s in self._signals]
        return np.concatenate(parts, axis=-1)  # (n_days, n_assets, n_signals)


def default_pipeline(windows: Sequence[int] = (7, 14, 30, 60)) -> SignalPipeline:
    """Standard pipeline used in training: rolling mean + rolling variance."""
    return SignalPipeline([
        RollingReturnMean(windows),
        RollingReturnVar(windows),
    ])
