"""
Top-level runner for the GBM Market Simulator.

Usage examples
──────────────
# Generate a PDF report (analytic param estimation, default stride=21d)
python run.py --report --estimate_market_params_analytically

# Report + gradient EM training, wider stride, more simulations
python run.py --report --stride 52 --n_sim 2000

# Execute paper-trading stock strategy only
python run.py --trade_stocks --estimate_market_params_analytically

# Execute paper-trading options strategy only
python run.py --trade_options --estimate_market_params_analytically

# Both stock and options strategies (each uses its own independent cash envelope)
python run.py --trade_stocks --trade_options --estimate_market_params_analytically

# Full run: report + both strategies, dry-run (log without placing orders)
python run.py --report --trade_stocks --trade_options --dry_run \\
              --estimate_market_params_analytically

# Override options cash allocation
python run.py --trade_options --options_cash_fraction 0.20 --put_cash_fraction 0.60 \\
              --estimate_market_params_analytically
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run")


def _require_env(key: str) -> str:
    val = os.getenv(key)
    if not val:
        logger.error(f"Environment variable {key} is not set. Check your .env file.")
        sys.exit(1)
    return val


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GBM Market Simulator — forecast, report, and paper-trading runner."
    )

    # ---- Actions ----
    p.add_argument(
        "--report", action="store_true",
        help="Generate the one-month-ahead PDF report in reports/.",
    )
    p.add_argument(
        "--trade_stocks", action="store_true",
        help=(
            "Execute the Alpaca paper-trading STOCK strategy "
            "(sell losers, reserve 20%%, buy winners)."
        ),
    )
    p.add_argument(
        "--trade_options", action="store_true",
        help=(
            "Execute the Alpaca paper-trading OPTIONS strategy "
            "(protective puts + calls).  Independent of --trade_stocks."
        ),
    )
    p.add_argument(
        "--dry_run", action="store_true",
        help="Log all trading decisions without submitting any orders.",
    )

    # ---- Model / training ----
    p.add_argument(
        "--estimate_market_params_analytically", action="store_true",
        help=(
            "Estimate mu_t and Sigma_t analytically (Ledoit-Wolf) rather than via "
            "gradient EM.  Faster; recommended for first runs."
        ),
    )
    p.add_argument(
        "--stride", type=int, default=None,
        help=(
            "Rolling window stride in trading days. "
            "Overrides the first value in .env STRIDE_DAYS."
        ),
    )
    p.add_argument(
        "--n_sim", type=int, default=None,
        help="Monte Carlo simulation paths for forecasting (default: .env N_SIM).",
    )
    p.add_argument(
        "--start_date", type=str, default=None,
        help="Start date for historical data (YYYY-MM-DD). Default: .env START_DATE.",
    )

    # ---- Weights ----
    p.add_argument(
        "--load_weights", action="store_true",
        help=(
            "Bypass training entirely and load previously saved C weights "
            "from --weights_path.  Data is still fetched so that mu_t / Sigma_t "
            "can be estimated from the most recent six months."
        ),
    )
    p.add_argument(
        "--weights_path", type=str, default="weights/C_weights.pt",
        help=(
            "File path used to save weights after training "
            "or to load weights when --load_weights is set.  "
            "Default: weights/C_weights.pt"
        ),
    )

    # ---- Covariate network ----
    p.add_argument(
        "--hidden_layer_dims", type=str, default=None,
        help=(
            "Comma-separated hidden layer widths for the macro covariate network, "
            "e.g. '128,64'.  Default: empty (linear map, same as original C_macro)."
        ),
    )
    p.add_argument(
        "--lambda_l1", type=float, default=None,
        help="L1 regularization coefficient on all model parameters. Overrides .env LAMBDA_L1.",
    )

    # ---- Options-specific ----
    p.add_argument(
        "--options_cash_fraction", type=float, default=None,
        help=(
            "Fraction of available cash to allocate to the options strategy "
            "(e.g. 0.15).  Overrides .env OPTIONS_CASH_FRACTION."
        ),
    )
    p.add_argument(
        "--put_cash_fraction", type=float, default=None,
        help=(
            "Of the deployable options cash, fraction going to puts vs. calls "
            "(e.g. 0.50 = 50/50 split).  Overrides .env PUT_CASH_FRACTION."
        ),
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not any([args.report, args.trade_stocks, args.trade_options]):
        logger.error(
            "Nothing to do. Pass at least one of: --report, --trade_stocks, --trade_options."
        )
        sys.exit(1)

    # ------------------------------------------------------------------ config
    fred_api_key  = _require_env("FRED_API_KEY")
    cache_dir     = os.getenv("CACHE_DIR", "data/cache")
    start_date    = args.start_date or os.getenv("START_DATE", "2014-01-01")
    n_sim         = args.n_sim or int(os.getenv("N_SIM", "1000"))
    dt            = float(os.getenv("DT", "0.003968254"))
    train_days    = int(os.getenv("TRAIN_DAYS", "126"))
    window_days   = int(os.getenv("WINDOW_DAYS", "147"))
    test_days     = window_days - train_days

    stride_env    = os.getenv("STRIDE_DAYS", "21,52,200")
    stride_defaults = [int(s.strip()) for s in stride_env.split(",")]
    stride        = args.stride if args.stride is not None else stride_defaults[0]

    lr_C            = float(os.getenv("LR_C", "1e-3"))
    n_epochs_C      = int(os.getenv("N_EPOCHS_C", "200"))
    n_epochs_params = int(os.getenv("N_EPOCHS_PARAMS", "100"))
    n_em_iters      = int(os.getenv("N_EM_ITERS", "5"))
    analytic        = args.estimate_market_params_analytically
    weights_path    = args.weights_path
    load_weights    = args.load_weights

    _hdims_env = os.getenv("HIDDEN_LAYER_DIMS", "")
    if args.hidden_layer_dims is not None:
        hidden_layer_dims = [int(x) for x in args.hidden_layer_dims.split(",") if x.strip()]
    else:
        hidden_layer_dims = [int(x) for x in _hdims_env.split(",") if x.strip()]

    lambda_l1 = (
        args.lambda_l1
        if args.lambda_l1 is not None
        else float(os.getenv("LAMBDA_L1", "1e-4"))
    )

    options_cash_fraction = (
        args.options_cash_fraction
        or float(os.getenv("OPTIONS_CASH_FRACTION", "0.15"))
    )
    put_cash_fraction = (
        args.put_cash_fraction
        or float(os.getenv("PUT_CASH_FRACTION", "0.50"))
    )

    mode_str = "load weights" if load_weights else ("analytic" if analytic else "gradient EM")
    hdims_str = str(hidden_layer_dims) if hidden_layer_dims else "[] (linear)"
    logger.info("=" * 64)
    logger.info("GBM Market Simulator")
    logger.info(f"  Training mode  : {mode_str}")
    if load_weights:
        logger.info(f"  Weights file   : {weights_path}")
    logger.info(f"  Macro net dims : {hdims_str}")
    logger.info(f"  Lambda L1      : {lambda_l1}")
    logger.info(f"  Stride         : {stride} trading days")
    logger.info(f"  N_sim          : {n_sim}")
    logger.info(f"  Data range     : {start_date} → today")
    logger.info(f"  Actions        : "
                f"{'report ' if args.report else ''}"
                f"{'trade_stocks ' if args.trade_stocks else ''}"
                f"{'trade_options ' if args.trade_options else ''}"
                f"{'[DRY RUN]' if args.dry_run else ''}")
    logger.info("=" * 64)

    # ------------------------------------------------------------------ data
    logger.info("Step 1/3 — Building market arrays…" if load_weights else "Step 1/4 — Building market arrays…")
    from data.dataset import build_market_arrays, WindowDataset
    from data.signals import default_pipeline

    arrays = build_market_arrays(
        cache_dir=cache_dir,
        fred_api_key=fred_api_key,
        start_date=start_date,
        pipeline=default_pipeline(),
    )
    n_assets  = len(arrays.tickers)
    n_rolling = arrays.signals.shape[-1]
    n_macro   = arrays.macro.shape[-1]
    logger.info(
        f"Arrays built: {n_assets} assets, "
        f"{n_rolling} rolling signals, {n_macro} macro signals."
    )

    # ------------------------------------------------------------------ model + C weights
    import torch
    from model.gbm import GBMModel
    from model.covariance import build_groups
    from training.trainer import TrainingConfig, AnalyticTrainer, GradientTrainer, TrainingResult
    from training.checkpointing import save_weights, load_weights as _load_weights

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    groups = build_groups(arrays.tickers, arrays.metadata)

    if load_weights:
        # ---- Bypass training: restore C from checkpoint ---------------------
        logger.info(f"Step 2/3 — Loading weights from {weights_path}…")
        try:
            model = _load_weights(weights_path, device=device)
        except (FileNotFoundError, KeyError) as exc:
            logger.error(str(exc))
            sys.exit(1)

        # Validate that the checkpoint is compatible with the current data
        if model.n_assets != n_assets or model.n_rolling != n_rolling or model.n_macro != n_macro:
            logger.error(
                f"Checkpoint shape mismatch — checkpoint has "
                f"(n_assets={model.n_assets}, n_rolling={model.n_rolling}, "
                f"n_macro={model.n_macro}) but current data has "
                f"(n_assets={n_assets}, n_rolling={n_rolling}, n_macro={n_macro}). "
                "Re-train with the current dataset first."
            )
            sys.exit(1)

        # window_params not needed: Forecaster re-estimates mu_t / Sigma_t analytically
        result = TrainingResult(
            model=model,
            window_params=[],
            groups=groups,
            arrays=arrays,
        )
        logger.info(f"Step 3/3 — Forecasting one month ahead…")

    else:
        # ---- Full training run ---------------------------------------------
        logger.info("Step 2/4 — Initialising GBM model…")
        logger.info(f"  Device: {device}")
        model  = GBMModel(
            n_assets=n_assets, n_rolling=n_rolling, n_macro=n_macro,
            hidden_layer_dims=hidden_layer_dims,
        )
        logger.info(f"  GICS sub-industry blocks: {len(groups)}")

        cfg = TrainingConfig(
            dt=dt,
            n_sim=min(n_sim, 200),
            lr_C=lr_C,
            lr_params=lr_C,
            n_epochs_C=n_epochs_C,
            n_epochs_params=n_epochs_params,
            n_em_iters=n_em_iters,
            device=device,
            lambda_l1=lambda_l1,
        )

        dataset = WindowDataset(arrays, train_days=train_days, test_days=test_days, stride=stride)
        logger.info(f"  WindowDataset: {len(dataset)} windows (stride={stride}d).")

        if len(dataset) == 0:
            logger.error(
                "No complete windows available. "
                "Try an earlier --start_date or smaller --stride."
            )
            sys.exit(1)

        logger.info("Step 3/4 — Training…")
        trainer = (AnalyticTrainer if analytic else GradientTrainer)(
            model, dataset, groups, arrays, cfg
        )
        result = trainer.train()
        logger.info("Training complete.")

        # Auto-save C weights after every successful training run
        save_weights(result.model, weights_path)

        logger.info("Step 4/4 — Forecasting one month ahead…")

    # ------------------------------------------------------------------ forecast
    from training.forecast import Forecaster

    forecaster = Forecaster(
        result=result, analytic=analytic, n_sim=n_sim,
        dt=dt, train_days=train_days, device=device,
    )
    forecast = forecaster.run()

    # Console summary
    top5 = forecast.pct_change["pct500"].nlargest(5)
    bot5 = forecast.pct_change["pct500"].nsmallest(5)
    logger.info("Top 5 (median % change):")
    for t, v in top5.items():
        logger.info(f"  {t:8s}  {v:+.2f}%")
    logger.info("Bottom 5 (median % change):")
    for t, v in bot5.items():
        logger.info(f"  {t:8s}  {v:+.2f}%")

    # ------------------------------------------------------------------ report
    if args.report:
        from report.generator import ReportGenerator
        report_path = Path("reports") / f"market_forecast_{date.today().isoformat()}.pdf"
        gen = ReportGenerator(forecast, report_date=date.today())
        gen.generate(str(report_path))
        logger.info(f"Report saved → {report_path.resolve()}")

    # ------------------------------------------------------------------ stocks
    if args.trade_stocks:
        from strategy.trader import AlpacaTrader
        alpaca_key    = _require_env("ALPACA_API_KEY")
        alpaca_secret = _require_env("ALPACA_API_SECRET")
        alpaca_url    = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

        trader    = AlpacaTrader(alpaca_key, alpaca_secret, alpaca_url)
        portfolio = trader.get_portfolio_summary()
        logger.info(
            f"Stock strategy — portfolio before: "
            f"equity=${portfolio['equity']:,.2f}, cash=${portfolio['cash']:,.2f}, "
            f"positions={portfolio['n_positions']}"
        )

        trade_log = trader.execute_strategy(forecast, dry_run=args.dry_run)
        mode = "DRY RUN" if args.dry_run else "LIVE"
        logger.info(
            f"[{mode}] Stocks: sold {len(trade_log.sold)}, "
            f"bought {len(trade_log.bought)}, "
            f"deployed ${trade_log.cash_deployed:,.2f}, "
            f"reserved ${trade_log.cash_reserved:,.2f}."
        )

    # ------------------------------------------------------------------ options
    if args.trade_options:
        from strategy.options_trader import OptionsTrader
        alpaca_key    = _require_env("ALPACA_API_KEY")
        alpaca_secret = _require_env("ALPACA_API_SECRET")
        alpaca_url    = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

        opt_trader = OptionsTrader(
            api_key=alpaca_key,
            api_secret=alpaca_secret,
            base_url=alpaca_url,
            options_cash_fraction=options_cash_fraction,
            put_cash_fraction=put_cash_fraction,
        )
        portfolio = opt_trader.get_portfolio_summary()
        logger.info(
            f"Options strategy — portfolio before: "
            f"equity=${portfolio['equity']:,.2f}, cash=${portfolio['cash']:,.2f}, "
            f"positions={portfolio['n_positions']}"
        )

        opt_log = opt_trader.execute_strategy(forecast, dry_run=args.dry_run)
        mode = "DRY RUN" if args.dry_run else "LIVE"
        logger.info(
            f"[{mode}] Options: "
            f"puts bought={len(opt_log.puts_bought)} (${opt_log.put_cash_used:,.2f}), "
            f"calls bought={len(opt_log.calls_bought)} (${opt_log.call_cash_used:,.2f}), "
            f"reserved=${opt_log.cash_reserved:,.2f}."
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
