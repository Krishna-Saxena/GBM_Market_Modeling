"""
Quantile regression (pinball) loss for GBM training.

For a predicted quantile q at level alpha:
    L_alpha(y, y_hat) = (y - y_hat) * alpha       if y >= y_hat
                       = (y_hat - y) * (1 - alpha) if y < y_hat

We minimize the sum of pinball losses at the 2.5th and 97.5th percentiles,
which yields a calibrated 95% prediction interval.
"""

import torch


def pinball_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantile: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Pinball (quantile regression) loss.

    Args:
        pred:     predicted quantile, any shape
        target:   actual values, same shape as pred
        quantile: target quantile level in (0, 1)
        mask:     optional bool tensor (same shape); loss only computed where True
    Returns:
        Scalar mean loss.
    """
    residual = target - pred
    loss = torch.where(residual >= 0, quantile * residual, (quantile - 1.0) * residual)
    if mask is not None:
        loss = loss * mask.float()
        denom = mask.float().sum().clamp(min=1.0)
        return loss.sum() / denom
    return loss.mean()


def interval_loss(
    lower: torch.Tensor,
    upper: torch.Tensor,
    target: torch.Tensor,
    low_q: float = 0.025,
    high_q: float = 0.975,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Combined pinball loss for both endpoints of a prediction interval.
    Returned value is the mean of lower-quantile and upper-quantile losses.
    """
    loss_low = pinball_loss(lower, target, low_q, mask)
    loss_high = pinball_loss(upper, target, high_q, mask)
    return (loss_low + loss_high) / 2.0
