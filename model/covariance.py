"""
Block-diagonal covariance matrix Sigma_t.

Blocks are defined by GICS sub-industry (using yfinance 'industry' field).
Two modes:
  - Analytic: Ledoit-Wolf shrinkage per block (sklearn), stored as Cholesky factor.
  - Gradient: each block's Cholesky factor L_k is an nn.Parameter.

The positive-definite constraint is enforced via:
    Sigma_k = L_k @ L_k.T + eps * I_k
where L_k is lower-triangular (we zero upper triangle and keep positive diagonal via softplus).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf

logger = logging.getLogger(__name__)

_EPS = 1e-6


class BlockDiagonalCovariance(nn.Module):
    """
    Sigma_t represented as a block-diagonal matrix partitioned by sub-industry.

    Internally stores one lower-triangular Cholesky factor L_k per block such that
        Sigma_k = L_k @ L_k.T + eps * I_k

    For Ledoit-Wolf mode, L_k is a buffer (non-differentiable).
    For gradient mode, L_k is an nn.Parameter.
    """

    def __init__(
        self,
        n_assets: int,
        groups: dict[str, list[int]],  # sub-industry -> sorted list of asset indices
        trainable: bool = False,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.device = device or torch.device("cpu")
        self.trainable = trainable

        # Ordered list of (group_name, [indices])
        self._group_names: list[str] = []
        self._group_indices: list[list[int]] = []
        for name, idxs in sorted(groups.items()):
            if idxs:
                self._group_names.append(name)
                self._group_indices.append(sorted(idxs))

        self._n_groups = len(self._group_names)

        # Register Cholesky factors
        if trainable:
            self.L_params = nn.ParameterList()
            for idxs in self._group_indices:
                n_k = len(idxs)
                L_init = torch.eye(n_k, dtype=torch.float32) * 0.1
                self.L_params.append(nn.Parameter(L_init))
        else:
            # Buffers (set by from_analytic)
            self._L_buffers: list[torch.Tensor] = []

    # ------------------------------------------------------------------
    # Factory: analytic Ledoit-Wolf estimation
    # ------------------------------------------------------------------

    @classmethod
    def from_analytic(
        cls,
        returns: np.ndarray,          # (n_days, n_assets) log returns
        groups: dict[str, list[int]], # sub-industry -> asset indices
        mask: Optional[np.ndarray] = None,  # (n_assets,) bool
        device: Optional[torch.device] = None,
    ) -> "BlockDiagonalCovariance":
        """
        Estimate Sigma_t via Ledoit-Wolf shrinkage per block and store as Cholesky factor.
        """
        obj = cls(returns.shape[1], groups, trainable=False, device=device)
        obj._L_buffers = []

        for name, idxs in zip(obj._group_names, obj._group_indices):
            n_k = len(idxs)
            ret_k = returns[:, idxs]

            # Remove rows with any NaN
            valid_rows = ~np.isnan(ret_k).any(axis=1)
            ret_k_clean = ret_k[valid_rows]

            if ret_k_clean.shape[0] < 2 or n_k == 1:
                # Fallback: diagonal with empirical variance
                if ret_k_clean.shape[0] >= 2:
                    var = np.var(ret_k_clean, axis=0)
                else:
                    var = np.ones(n_k) * 1e-4
                sigma_k = np.diag(var) + _EPS * np.eye(n_k)
            else:
                try:
                    lw = LedoitWolf(assume_centered=False)
                    lw.fit(ret_k_clean)
                    sigma_k = lw.covariance_ + _EPS * np.eye(n_k)
                except Exception as e:
                    logger.warning(f"LedoitWolf failed for block '{name}': {e}. Using diagonal.")
                    var = np.var(ret_k_clean, axis=0).clip(1e-8)
                    sigma_k = np.diag(var) + _EPS * np.eye(n_k)

            try:
                L_k = np.linalg.cholesky(sigma_k)
            except np.linalg.LinAlgError:
                # Regularize more aggressively if Cholesky fails
                sigma_k += np.eye(n_k) * sigma_k.diagonal().max() * 0.01
                try:
                    L_k = np.linalg.cholesky(sigma_k)
                except np.linalg.LinAlgError:
                    L_k = np.diag(np.sqrt(sigma_k.diagonal().clip(1e-10)))

            obj._L_buffers.append(torch.tensor(L_k, dtype=torch.float32, device=device))

        return obj

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def _get_L(self, k: int) -> torch.Tensor:
        """Return the lower-triangular Cholesky factor for block k (enforcing PD)."""
        if self.trainable:
            L_raw = self.L_params[k]
            # Keep lower-triangular and ensure positive diagonal via softplus
            L = torch.tril(L_raw)
            diag_idx = torch.arange(L.shape[0], device=L.device)
            L = L.clone()
            L[diag_idx, diag_idx] = torch.nn.functional.softplus(L_raw[diag_idx, diag_idx]) + _EPS
            return L
        else:
            return self._L_buffers[k].to(self.device)

    def apply_noise(self, noise: torch.Tensor) -> torch.Tensor:
        """
        Compute Sigma_t^{1/2} @ noise = L @ noise, block by block.

        Args:
            noise: (n_sim, n_assets) or (n_assets,)
        Returns:
            Same shape as input.
        """
        batched = noise.dim() == 2
        if not batched:
            noise = noise.unsqueeze(0)

        result = torch.zeros_like(noise)
        for k, idxs in enumerate(self._group_indices):
            L_k = self._get_L(k)                            # (n_k, n_k)
            noise_k = noise[:, idxs]                        # (n_sim, n_k)
            # result_k = noise_k @ L_k.T  ↔  (L_k @ noise_k.T).T
            result[:, idxs] = noise_k @ L_k.t()

        return result if batched else result.squeeze(0)

    def get_block_sigma(self, k: int) -> torch.Tensor:
        """Return Sigma_k = L_k @ L_k.T + eps * I  for block k."""
        L_k = self._get_L(k)
        return L_k @ L_k.t() + _EPS * torch.eye(L_k.shape[0], device=L_k.device)

    def get_full_matrix(self, max_size: Optional[int] = None) -> torch.Tensor:
        """
        Assemble the full block-diagonal (n_assets × n_assets) covariance matrix.
        If max_size is set and n_assets > max_size, returns a downsampled version
        by averaging within blocks (used for visualization).
        """
        result = torch.zeros(self.n_assets, self.n_assets, dtype=torch.float32)
        for k, idxs in enumerate(self._group_indices):
            sigma_k = self.get_block_sigma(k).detach().cpu()
            for i, gi in enumerate(idxs):
                for j, gj in enumerate(idxs):
                    result[gi, gj] = sigma_k[i, j]
        return result

    def sector_covariance_matrix(
        self,
        asset_sectors: list[str],
        sectors: list[str],
    ) -> np.ndarray:
        """
        Aggregate Sigma into an (n_sectors × n_sectors) matrix by summing
        the diagonal blocks for each sector pair.
        Returns a symmetric matrix of average within/across-sector variances.
        """
        n_s = len(sectors)
        sector_idx = {s: i for i, s in enumerate(sectors)}
        agg = np.zeros((n_s, n_s), dtype=np.float64)
        counts = np.zeros((n_s, n_s), dtype=np.int64)

        full = self.get_full_matrix().numpy()
        for i in range(self.n_assets):
            for j in range(self.n_assets):
                si = sector_idx.get(asset_sectors[i], -1)
                sj = sector_idx.get(asset_sectors[j], -1)
                if si >= 0 and sj >= 0:
                    agg[si, sj] += full[i, j]
                    counts[si, sj] += 1

        with np.errstate(invalid="ignore"):
            return np.where(counts > 0, agg / counts, 0.0)

    def block_volatilities(self) -> dict[str, float]:
        """
        Per-block volatility as trace(Sigma_k) / n_k (mean variance within block).
        Used for ranking industries/sectors by volatility in the report.
        """
        result: dict[str, float] = {}
        for k, name in enumerate(self._group_names):
            sigma_k = self.get_block_sigma(k).detach()
            n_k = sigma_k.shape[0]
            result[name] = float(sigma_k.trace()) / max(n_k, 1)
        return result

    def get_asset_daily_stds(self, tickers: list[str]) -> dict[str, float]:
        """
        Return per-asset daily standard deviation (sqrt of diagonal of Sigma_t).

        Used by the options trader to compute Black-Scholes deltas from our
        model's own volatility estimates rather than market-implied vol.

        Args:
            tickers: full ordered list of ticker strings (length == n_assets).
        Returns:
            dict mapping ticker -> daily std  (annualise by × sqrt(252)).
        """
        stds: dict[str, float] = {}
        for k, idxs in enumerate(self._group_indices):
            try:
                sigma_k = self.get_block_sigma(k).detach().cpu()
                for pos, asset_idx in enumerate(idxs):
                    if asset_idx < len(tickers):
                        daily_var = float(sigma_k[pos, pos])
                        stds[tickers[asset_idx]] = float(daily_var ** 0.5)
            except Exception as e:
                logger.debug(f"Could not extract std for block {k}: {e}")
        return stds


def build_groups(
    tickers: list[str],
    metadata: "pd.DataFrame",  # [ticker, sector, industry]
) -> dict[str, list[int]]:
    """
    Map GICS sub-industry (industry field) -> list of asset indices.
    Assets with unknown industry are grouped together.
    """
    import pandas as pd
    ticker_to_idx = {t: i for i, t in enumerate(tickers)}
    meta_dict = {}
    for _, row in metadata.iterrows():
        meta_dict[row["ticker"]] = row.get("industry", "Unknown") or "Unknown"

    groups: dict[str, list[int]] = {}
    for ticker, idx in ticker_to_idx.items():
        industry = meta_dict.get(ticker, "Unknown")
        if not industry or industry == "nan":
            industry = "Unknown"
        groups.setdefault(industry, []).append(idx)

    return groups
