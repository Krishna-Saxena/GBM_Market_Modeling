"""
Modified Black-Scholes GBM model.

SDE (discrete-time, daily steps):
    S_{t+dt} - S_t = S_t * ((mu_t + C @ X_t - r_t) + Sigma_t @ dB_t) * dt

where:
    dB_t  ~ Normal(0, I_{n_assets})   (standard Brownian increments, not scaled by sqrt(dt))
    dt    = 1/252  (one trading day as fraction of year)
    mu_t  : (n_assets,)   per-asset drift (per-window parameter)
    C     : learnable global mapping, decomposed into:
              C_rolling (n_assets, n_rolling) — per-asset linear map over rolling signals
              macro_net  CovariateNet(n_macro -> n_assets) — optionally non-linear macro map
    X_t   : [X_rolling (n_assets, n_rolling), X_macro (n_macro,)]
    r_t   : scalar daily risk-free rate (FedFunds / 252)
    Sigma_t: BlockDiagonalCovariance (applies L_k to noise block-by-block)

Note on Brownian scaling: the spec uses dB_t ~ N(0,I)*dt, which means Sigma_t
absorbs a 1/sqrt(dt) factor relative to the annualized volatility convention.
We follow the spec exactly for consistency with the training objective.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from model.covariance import BlockDiagonalCovariance


class CovariateNet(nn.Module):
    """
    Maps a global covariate vector x_t (n_in,) to per-asset adjustments (n_out,).

    Architecture for hidden_layer_dims = [h1, h2, ...]:
        LayerNorm(n_in)  -> Linear(n_in, h1)  -> ReLU
        LayerNorm(h1)    -> Linear(h1, h2)    -> ReLU
        ...
        LayerNorm(h_last) -> Linear(h_last, n_out)

    For hidden_layer_dims = [] (default), collapses to:
        LayerNorm(n_in) -> Linear(n_in, n_out)   [purely linear map]
    """

    def __init__(self, n_in: int, n_out: int, hidden_layer_dims: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        dims = [n_in] + list(hidden_layer_dims)
        for i in range(len(dims) - 1):
            layers.append(nn.LayerNorm(dims[i]))
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.LayerNorm(dims[-1]))
        layers.append(nn.Linear(dims[-1], n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GBMModel(nn.Module):
    """
    Learnable global parameters: C_rolling (per-asset linear) and macro_net (CovariateNet).
    Per-window parameters (mu_t, Sigma_t) are supplied externally.
    """

    def __init__(
        self,
        n_assets: int,
        n_rolling: int,
        n_macro: int,
        hidden_layer_dims: list[int] = [],
    ):
        super().__init__()
        self.n_assets = n_assets
        self.n_rolling = n_rolling
        self.n_macro = n_macro
        self.hidden_layer_dims = list(hidden_layer_dims)

        # C_rolling[i, j] = weight that asset i places on its j-th rolling signal
        self.C_rolling = nn.Parameter(torch.zeros(n_assets, n_rolling))
        nn.init.normal_(self.C_rolling, std=0.01)

        # Macro: linear map (hidden=[]) or deep NN mapping (n_macro,) -> (n_assets,)
        self.macro_net = CovariateNet(n_macro, n_assets, hidden_layer_dims)
        nn.init.normal_(self.macro_net.net[-1].weight, std=0.01)
        nn.init.zeros_(self.macro_net.net[-1].bias)

    # ------------------------------------------------------------------
    # Drift computation
    # ------------------------------------------------------------------

    def compute_drift(
        self,
        X_rolling: torch.Tensor,   # (n_assets, n_rolling)
        X_macro: torch.Tensor,     # (n_macro,)
        mu_t: torch.Tensor,        # (n_assets,)
        r_t: torch.Tensor,         # scalar
        mask: Optional[torch.Tensor] = None,  # (n_assets,) bool
    ) -> torch.Tensor:
        """
        Returns per-asset drift vector: mu_t + C_rolling*X_rolling + macro_net(X_macro) - r_t
        Shape: (n_assets,)
        """
        rolling_contrib = (self.C_rolling * X_rolling).sum(dim=-1)   # (n_assets,)
        macro_contrib = self.macro_net(X_macro)                        # (n_assets,)

        drift = mu_t + rolling_contrib + macro_contrib - r_t           # (n_assets,)

        if mask is not None:
            drift = drift * mask.float()
        return drift

    # ------------------------------------------------------------------
    # Path simulation
    # ------------------------------------------------------------------

    def simulate(
        self,
        S0: torch.Tensor,                   # (n_assets,) starting prices (normalized)
        X_rolling: torch.Tensor,            # (n_assets, n_rolling)
        X_macro: torch.Tensor,              # (n_macro,)
        mu_t: torch.Tensor,                 # (n_assets,)
        sigma: BlockDiagonalCovariance,
        r_t: torch.Tensor,                  # scalar
        n_steps: int,
        n_sim: int,
        dt: float,
        mask: Optional[torch.Tensor] = None,  # (n_assets,) bool
    ) -> torch.Tensor:
        """
        Simulate n_sim paths of n_steps from S0.

        Returns:
            paths: (n_sim, n_steps + 1, n_assets)  — includes S0 at step 0
        """
        device = S0.device
        drift = self.compute_drift(X_rolling, X_macro, mu_t, r_t, mask)  # (n_assets,)

        paths = torch.zeros(n_sim, n_steps + 1, self.n_assets, device=device)
        paths[:, 0, :] = S0.unsqueeze(0).expand(n_sim, -1)

        S = paths[:, 0, :].clone()  # (n_sim, n_assets)
        for t in range(n_steps):
            noise = torch.randn(n_sim, self.n_assets, device=device)  # dB_t ~ N(0,I)
            sigma_noise = sigma.apply_noise(noise)                      # (n_sim, n_assets)
            dS = S * (drift.unsqueeze(0) + sigma_noise) * dt
            S = S + dS
            S = S.clamp(min=1e-6)
            if mask is not None:
                S = S * mask.unsqueeze(0).float()
            paths[:, t + 1, :] = S

        return paths

    def predict_quantiles(
        self,
        S0: torch.Tensor,
        X_rolling: torch.Tensor,
        X_macro: torch.Tensor,
        mu_t: torch.Tensor,
        sigma: BlockDiagonalCovariance,
        r_t: torch.Tensor,
        n_steps: int,
        n_sim: int,
        dt: float,
        quantiles: list[float] = (0.025, 0.5, 0.975),
        mask: Optional[torch.Tensor] = None,
    ) -> dict[float, torch.Tensor]:
        """
        Simulate and compute price quantiles at the final step.

        Returns:
            dict mapping quantile -> (n_assets,) tensor of predicted prices
        """
        paths = self.simulate(S0, X_rolling, X_macro, mu_t, sigma, r_t,
                              n_steps, n_sim, dt, mask)
        S_final = paths[:, -1, :]  # (n_sim, n_assets)

        return {
            q: torch.quantile(S_final, q, dim=0)
            for q in quantiles
        }

    def predict_quantile_paths(
        self,
        S0: torch.Tensor,
        X_rolling: torch.Tensor,
        X_macro: torch.Tensor,
        mu_t: torch.Tensor,
        sigma: BlockDiagonalCovariance,
        r_t: torch.Tensor,
        n_steps: int,
        n_sim: int,
        dt: float,
        quantiles: list[float] = (0.025, 0.5, 0.975),
        mask: Optional[torch.Tensor] = None,
    ) -> dict[float, torch.Tensor]:
        """
        Compute per-step quantile paths (for chart generation in report).

        Returns:
            dict mapping quantile -> (n_steps+1, n_assets)
        """
        paths = self.simulate(S0, X_rolling, X_macro, mu_t, sigma, r_t,
                              n_steps, n_sim, dt, mask)
        return {
            q: torch.quantile(paths, q, dim=0)   # (n_steps+1, n_assets)
            for q in quantiles
        }
