"""
Two training modes for the GBM model:

AnalyticTrainer  (--estimate_market_params_analytically)
────────────────────────────────────────────────────────
  1. For each window: compute mu_t (mean log return) and Sigma_t (Ledoit-Wolf)
     analytically from the 6-month training data.
  2. Train the global model parameters (C_rolling + macro_net) via gradient
     descent using the interval pinball loss + L1 regularization, holding
     mu_t and Sigma_t fixed.

GradientTrainer  (default)
──────────────────────────
  EM-style alternating optimization:
    E-step: fix model params, optimize per-window {mu_t, L_k blocks} via gradient descent.
    M-step: fix {mu_t, L_k}, optimize global model params via gradient descent + L1.
  Repeat for N_EM_ITERS iterations.

Both trainers return a TrainingResult with:
  - trained GBMModel (with optimized C_rolling + macro_net)
  - per-window mu_t tensors
  - per-window BlockDiagonalCovariance instances
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import WindowDataset
from model.covariance import BlockDiagonalCovariance, build_groups
from model.gbm import GBMModel
from training.loss import interval_loss

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    dt: float = 1 / 252
    n_sim: int = 500            # simulations per window during training (lower for speed)
    lr_C: float = 1e-3
    lr_params: float = 1e-3
    n_epochs_C: int = 200
    n_epochs_params: int = 100
    n_em_iters: int = 5
    device: str = "cpu"
    low_q: float = 0.025
    high_q: float = 0.975
    lambda_l1: float = 1e-4     # L1 regularization on all model parameters


@dataclass
class WindowParams:
    """Stores the per-window mu_t and Sigma_t after training."""
    mu_t: torch.Tensor                      # (n_assets,)
    sigma: BlockDiagonalCovariance
    window_idx: int


@dataclass
class TrainingResult:
    model: GBMModel
    window_params: list[WindowParams]
    groups: dict[str, list[int]]
    arrays: "MarketArrays"  # type: ignore[name-defined]


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _l1_penalty(model: GBMModel, lambda_l1: float) -> torch.Tensor:
    """L1 penalty over all model parameters."""
    return lambda_l1 * sum(p.abs().sum() for p in model.parameters())


# ---------------------------------------------------------------------------
# Analytic Trainer
# ---------------------------------------------------------------------------

class AnalyticTrainer:
    """One-pass analytic estimation of mu_t / Sigma_t, then global params via gradient."""

    def __init__(
        self,
        model: GBMModel,
        dataset: WindowDataset,
        groups: dict[str, list[int]],
        arrays,
        config: TrainingConfig,
    ):
        self.model = model
        self.dataset = dataset
        self.groups = groups
        self.arrays = arrays
        self.cfg = config
        self.device = torch.device(config.device)
        self.model.to(self.device)

    def train(self) -> TrainingResult:
        logger.info(f"AnalyticTrainer: estimating parameters for {len(self.dataset)} windows…")
        window_params = self._estimate_all_windows()

        logger.info(f"AnalyticTrainer: training model params for {self.cfg.n_epochs_C} epochs…")
        self._train_C(window_params)

        return TrainingResult(
            model=self.model,
            window_params=window_params,
            groups=self.groups,
            arrays=self.arrays,
        )

    def _estimate_all_windows(self) -> list[WindowParams]:
        params: list[WindowParams] = []
        for i in range(len(self.dataset)):
            item = self.dataset[i]
            S_raw = item["S_train_raw"].numpy()   # (train_days, n_assets)
            mask_np = item["mask"].numpy()         # (n_assets,) bool

            log_ret = np.log(S_raw[1:] / S_raw[:-1].clip(1e-10))  # (train_days-1, n_assets)
            log_ret[:, ~mask_np] = 0.0

            mu_np = log_ret.mean(axis=0)  # (n_assets,)

            sigma = BlockDiagonalCovariance.from_analytic(
                log_ret, self.groups, mask=mask_np, device=self.device
            )

            mu_t = torch.tensor(mu_np, dtype=torch.float32, device=self.device)
            params.append(WindowParams(mu_t=mu_t, sigma=sigma, window_idx=i))
        return params

    def _train_C(self, window_params: list[WindowParams]) -> None:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr_C)
        self.model.train()

        for epoch in range(self.cfg.n_epochs_C):
            total_loss = 0.0
            for wp in window_params:
                item = self.dataset[wp.window_idx]
                base_loss = self._window_loss(item, wp.mu_t, wp.sigma)
                if base_loss is None:
                    continue
                loss = base_loss + _l1_penalty(self.model, self.cfg.lambda_l1)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 20 == 0:
                logger.info(f"  Epoch {epoch+1}/{self.cfg.n_epochs_C} — loss: {total_loss/max(len(window_params),1):.6f}")

    def _window_loss(
        self, item: dict, mu_t: torch.Tensor, sigma: BlockDiagonalCovariance
    ) -> Optional[torch.Tensor]:
        S_train = item["S_train"].to(self.device)
        S_test = item["S_test"].to(self.device)
        X_rolling = item["X_rolling"].to(self.device)
        X_macro = item["X_macro"].to(self.device)
        r_t = item["r_t"].to(self.device)
        mask = item["mask"].to(self.device)

        if mask.sum() < 2:
            return None

        S0 = S_train[-1]  # last price in training window
        S_target = S_test[-1]  # actual price at end of test window

        preds = self.model.predict_quantiles(
            S0, X_rolling, X_macro, mu_t, sigma,
            r_t, n_steps=S_test.shape[0], n_sim=self.cfg.n_sim,
            dt=self.cfg.dt, quantiles=[self.cfg.low_q, self.cfg.high_q],
            mask=mask,
        )
        lower = preds[self.cfg.low_q]
        upper = preds[self.cfg.high_q]

        return interval_loss(lower, upper, S_target, self.cfg.low_q, self.cfg.high_q, mask)


# ---------------------------------------------------------------------------
# Gradient Trainer (EM)
# ---------------------------------------------------------------------------

class GradientTrainer:
    """EM-style: alternately optimize {mu_t, Sigma_t} per window and global model params."""

    def __init__(
        self,
        model: GBMModel,
        dataset: WindowDataset,
        groups: dict[str, list[int]],
        arrays,
        config: TrainingConfig,
    ):
        self.model = model
        self.dataset = dataset
        self.groups = groups
        self.arrays = arrays
        self.cfg = config
        self.device = torch.device(config.device)
        self.model.to(self.device)

    def train(self) -> TrainingResult:
        logger.info(f"GradientTrainer: initializing per-window parameters…")
        window_params = self._init_window_params()

        for em_iter in range(self.cfg.n_em_iters):
            logger.info(f"EM iteration {em_iter+1}/{self.cfg.n_em_iters}")
            logger.info("  E-step: optimizing mu_t and Sigma_t…")
            self._e_step(window_params)
            logger.info("  M-step: optimizing model parameters…")
            self._m_step(window_params)

        return TrainingResult(
            model=self.model,
            window_params=window_params,
            groups=self.groups,
            arrays=self.arrays,
        )

    def _init_window_params(self) -> list[WindowParams]:
        params: list[WindowParams] = []
        for i in range(len(self.dataset)):
            item = self.dataset[i]
            S_raw = item["S_train_raw"].numpy()
            mask_np = item["mask"].numpy()
            log_ret = np.log(S_raw[1:] / S_raw[:-1].clip(1e-10))
            log_ret[:, ~mask_np] = 0.0
            mu_init = log_ret.mean(axis=0)

            sigma = BlockDiagonalCovariance.from_analytic(
                log_ret, self.groups, mask=mask_np, device=self.device
            )
            sigma_trainable = BlockDiagonalCovariance(
                self.model.n_assets, self.groups, trainable=True, device=self.device
            )
            for k in range(sigma_trainable._n_groups):
                L_buf = sigma._L_buffers[k]
                with torch.no_grad():
                    sigma_trainable.L_params[k].copy_(L_buf.to(self.device))

            mu_t = nn.Parameter(
                torch.tensor(mu_init, dtype=torch.float32, device=self.device)
            )
            params.append(WindowParams(mu_t=mu_t, sigma=sigma_trainable, window_idx=i))
        return params

    def _e_step(self, window_params: list[WindowParams]) -> None:
        """Optimize per-window {mu_t, L_k} with all model params frozen."""
        for param in self.model.parameters():
            param.requires_grad_(False)

        for wp in window_params:
            per_window_params = [wp.mu_t] + list(wp.sigma.L_params)
            optimizer = torch.optim.Adam(per_window_params, lr=self.cfg.lr_params)
            item = self.dataset[wp.window_idx]

            for _ in range(self.cfg.n_epochs_params):
                loss = self._window_loss_gradient(item, wp.mu_t, wp.sigma)
                if loss is None:
                    break
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(per_window_params, max_norm=1.0)
                optimizer.step()

        for param in self.model.parameters():
            param.requires_grad_(True)

    def _m_step(self, window_params: list[WindowParams]) -> None:
        """Optimize global model params with per-window params frozen."""
        for wp in window_params:
            wp.mu_t.requires_grad_(False)
            for p in wp.sigma.L_params:
                p.requires_grad_(False)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr_C)
        self.model.train()

        for epoch in range(self.cfg.n_epochs_C):
            total_loss = 0.0
            for wp in window_params:
                item = self.dataset[wp.window_idx]
                base_loss = self._window_loss_gradient(item, wp.mu_t, wp.sigma)
                if base_loss is None:
                    continue
                loss = base_loss + _l1_penalty(self.model, self.cfg.lambda_l1)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 50 == 0:
                avg = total_loss / max(len(window_params), 1)
                logger.info(f"    C epoch {epoch+1}: loss={avg:.6f}")

        for wp in window_params:
            wp.mu_t.requires_grad_(True)
            for p in wp.sigma.L_params:
                p.requires_grad_(True)

    def _window_loss_gradient(
        self, item: dict, mu_t: torch.Tensor, sigma: BlockDiagonalCovariance
    ) -> Optional[torch.Tensor]:
        S_train = item["S_train"].to(self.device)
        S_test = item["S_test"].to(self.device)
        X_rolling = item["X_rolling"].to(self.device)
        X_macro = item["X_macro"].to(self.device)
        r_t = item["r_t"].to(self.device)
        mask = item["mask"].to(self.device)

        if mask.sum() < 2:
            return None

        S0 = S_train[-1]
        S_target = S_test[-1]

        preds = self.model.predict_quantiles(
            S0, X_rolling, X_macro, mu_t, sigma,
            r_t, n_steps=S_test.shape[0], n_sim=self.cfg.n_sim,
            dt=self.cfg.dt, quantiles=[self.cfg.low_q, self.cfg.high_q],
            mask=mask,
        )
        lower = preds[self.cfg.low_q]
        upper = preds[self.cfg.high_q]
        return interval_loss(lower, upper, S_target, self.cfg.low_q, self.cfg.high_q, mask)
