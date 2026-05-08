"""
Save and load GBM model parameters (C_rolling + macro_net).

Only the global parameters that are shared across all training windows are
persisted.  Per-window quantities (mu_t, Sigma_t) are cheap to re-estimate
analytically at inference time and are therefore not saved.

Checkpoint schema (torch .pt file)
───────────────────────────────────
{
    "state_dict"       : OrderedDict  full model.state_dict()
    "n_assets"         : int
    "n_rolling"        : int
    "n_macro"          : int
    "hidden_layer_dims": list[int]
    "saved_at"         : str          ISO-8601 UTC timestamp
}
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import torch

from model.gbm import GBMModel

logger = logging.getLogger(__name__)

_SCHEMA_KEYS = {"state_dict", "n_assets", "n_rolling", "n_macro", "hidden_layer_dims"}


def save_weights(model: GBMModel, path: str) -> None:
    """
    Persist the full model state to *path*.

    The parent directory is created automatically.  Any existing file at
    *path* is overwritten.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "state_dict":        model.state_dict(),
        "n_assets":          model.n_assets,
        "n_rolling":         model.n_rolling,
        "n_macro":           model.n_macro,
        "hidden_layer_dims": model.hidden_layer_dims,
        "saved_at":          datetime.now(timezone.utc).isoformat(),
    }
    torch.save(checkpoint, dest)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Weights saved → {dest}  "
        f"(hidden_layer_dims={model.hidden_layer_dims}, "
        f"n_params={n_params:,})"
    )


def load_weights(path: str, device: str = "cpu") -> GBMModel:
    """
    Restore a GBMModel from a checkpoint produced by :func:`save_weights`.

    Args:
        path   : path to the .pt checkpoint file.
        device : torch device string to place the model on.

    Returns:
        GBMModel with all parameters loaded, in eval mode.

    Raises:
        FileNotFoundError : if *path* does not exist.
        KeyError          : if the checkpoint is missing required keys or uses
                            the old C_rolling/C_macro format.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(
            f"Weights file not found: {src}\n"
            "Run without --load_weights first to train and save a checkpoint."
        )

    # weights_only=False is safe here because we own the checkpoint files.
    checkpoint: dict = torch.load(src, map_location=device, weights_only=False)

    # Detect old checkpoint format (pre-CovariateNet) and fail fast.
    if "C_macro" in checkpoint and "state_dict" not in checkpoint:
        raise KeyError(
            f"Checkpoint at {src} uses the old format (C_rolling / C_macro tensors) "
            "and is incompatible with the current model (which uses macro_net). "
            "Re-train with the current codebase to generate a compatible checkpoint."
        )

    missing = _SCHEMA_KEYS - checkpoint.keys()
    if missing:
        raise KeyError(
            f"Checkpoint at {src} is missing keys: {missing}. "
            "It may have been saved by an older version of this code."
        )

    model = GBMModel(
        n_assets          = int(checkpoint["n_assets"]),
        n_rolling         = int(checkpoint["n_rolling"]),
        n_macro           = int(checkpoint["n_macro"]),
        hidden_layer_dims = list(checkpoint["hidden_layer_dims"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()

    logger.info(
        f"Weights loaded ← {src}  "
        f"(saved {checkpoint.get('saved_at', 'unknown')}, "
        f"n_assets={checkpoint['n_assets']}, "
        f"hidden_layer_dims={checkpoint['hidden_layer_dims']})"
    )
    return model
