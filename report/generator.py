"""
PDF report generator using matplotlib PdfPages.

Pages:
  1. Title page
  2. Top 10 assets by median % price change (table + bar chart with CI)
  3. Bottom 10 assets by median % price change (table + bar chart with CI)
  4-8.  Price forecast charts for top 5 assets (confidence band over 21 days)
  9-13. Price forecast charts for bottom 5 assets
  14. Top/Bottom industries by volatility (trace of Sigma_t block)
  15. Sub-industry covariance heatmap (block-diagonal, reordered)
  16. Sector-level covariance heatmap (aggregated 11×11)
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import seaborn as sns

from training.forecast import ForecastResult

logger = logging.getLogger(__name__)

_PALETTE = {
    "primary": "#1f4e79",
    "accent": "#2e75b6",
    "low": "#c00000",
    "high": "#375623",
    "band": "#bdd7ee",
    "mid": "#2e75b6",
}


class ReportGenerator:
    def __init__(self, forecast: ForecastResult, report_date: Optional[date] = None):
        self.fc = forecast
        self.report_date = report_date or date.today()
        self._meta_map = (
            forecast.metadata.set_index("ticker")
            if "ticker" in forecast.metadata.columns
            else pd.DataFrame()
        )

    def generate(self, output_path: str) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Generating report → {path}")

        with PdfPages(str(path)) as pdf:
            self._title_page(pdf)
            self._top_bottom_table(pdf, top=True)
            self._top_bottom_table(pdf, top=False)
            self._forecast_charts(pdf, top=True)
            self._forecast_charts(pdf, top=False)
            self._volatility_ranking(pdf)
            self._subindustry_covariance(pdf)
            self._sector_covariance(pdf)

        logger.info("Report complete.")

    # ------------------------------------------------------------------
    # Page builders
    # ------------------------------------------------------------------

    def _title_page(self, pdf: PdfPages) -> None:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        ax.text(0.5, 0.72, "GBM Market Simulator", ha="center", va="center",
                fontsize=36, fontweight="bold", color=_PALETTE["primary"],
                transform=ax.transAxes)
        ax.text(0.5, 0.60, "One-Month Ahead Market Forecast", ha="center", va="center",
                fontsize=20, color=_PALETTE["accent"], transform=ax.transAxes)
        ax.text(0.5, 0.50, f"Report date: {self.report_date.isoformat()}",
                ha="center", va="center", fontsize=14, color="gray",
                transform=ax.transAxes)
        ax.text(0.5, 0.44, f"Universe: {len(self.fc.tickers)} assets",
                ha="center", va="center", fontsize=12, color="gray",
                transform=ax.transAxes)
        ax.text(0.5, 0.35,
                "Model: Modified Black-Scholes GBM\n"
                "Confidence intervals: 95% (2.5th – 97.5th percentile)\n"
                "Volatility: trace(Σ) per GICS sub-industry block",
                ha="center", va="center", fontsize=11, color="#444",
                transform=ax.transAxes, linespacing=1.8)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    def _top_bottom_table(self, pdf: PdfPages, top: bool) -> None:
        pct = self.fc.pct_change.copy()
        prices = self.fc.price_quantiles.copy()
        current = self.fc.current_prices

        valid = pct.dropna(subset=["pct500"])
        if top:
            selected = valid.nlargest(10, "pct500")
            title = "Top 10 Assets — Forecast % Price Change"
        else:
            selected = valid.nsmallest(10, "pct500")
            title = "Bottom 10 Assets — Forecast % Price Change"

        tickers = selected.index.tolist()
        names = [self._meta_map.loc[t, "name"] if t in self._meta_map.index else t for t in tickers]
        industries = [self._meta_map.loc[t, "industry"] if t in self._meta_map.index else "—" for t in tickers]

        fig, (ax_table, ax_bar) = plt.subplots(
            1, 2, figsize=(17, 6),
            gridspec_kw={"width_ratios": [1.6, 1]}
        )
        fig.suptitle(title, fontsize=15, fontweight="bold", color=_PALETTE["primary"], y=1.01)

        # --- Table ---
        table_data = []
        for t in tickers:
            cur = current[t]
            p025 = prices.loc[t, "p025"]
            p500 = prices.loc[t, "p500"]
            p975 = prices.loc[t, "p975"]
            pct025 = pct.loc[t, "pct025"]
            pct500 = pct.loc[t, "pct500"]
            pct975 = pct.loc[t, "pct975"]
            table_data.append([
                t,
                self._meta_map.loc[t, "industry"] if t in self._meta_map.index else "—",
                f"${cur:.2f}",
                f"${p025:.2f} – ${p975:.2f}",
                f"${p500:.2f}",
                f"{pct025:+.1f}% – {pct975:+.1f}%",
                f"{pct500:+.1f}%",
            ])

        col_labels = ["Ticker", "Industry", "Current", "Price 95% CI", "Price (med)",
                      "% Chg 95% CI", "% Chg (med)"]
        ax_table.axis("off")
        tbl = ax_table.table(
            cellText=table_data, colLabels=col_labels,
            cellLoc="center", loc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)
        tbl.scale(1, 1.5)
        for (r, c), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_facecolor(_PALETTE["primary"])
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#e8f0f8")

        # --- Bar chart with error bars ---
        pct500_vals = [pct.loc[t, "pct500"] for t in tickers]
        pct_lo = [pct.loc[t, "pct500"] - pct.loc[t, "pct025"] for t in tickers]
        pct_hi = [pct.loc[t, "pct975"] - pct.loc[t, "pct500"] for t in tickers]

        colors = [_PALETTE["high"] if v >= 0 else _PALETTE["low"] for v in pct500_vals]
        y_pos = np.arange(len(tickers))
        ax_bar.barh(y_pos, pct500_vals, xerr=[pct_lo, pct_hi],
                    color=colors, ecolor="gray", capsize=3, height=0.6)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(tickers, fontsize=8)
        ax_bar.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax_bar.set_xlabel("Forecast % Price Change", fontsize=9)
        ax_bar.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
        ax_bar.invert_yaxis()
        ax_bar.set_title("Median with 95% CI", fontsize=10)
        sns.despine(ax=ax_bar)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    def _forecast_charts(self, pdf: PdfPages, top: bool, n: int = 5) -> None:
        pct = self.fc.pct_change.dropna(subset=["pct500"])
        selected = pct.nlargest(n, "pct500") if top else pct.nsmallest(n, "pct500")
        tickers = selected.index.tolist()
        label = "Top" if top else "Bottom"

        fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=False)
        if n == 1:
            axes = [axes]

        days = np.arange(self.fc.forecast_days + 1)
        for ax, ticker in zip(axes, tickers):
            tidx = self.fc.tickers.index(ticker)
            cur = self.fc.current_prices[ticker]

            lo_path = self.fc.price_paths[0.025][:, tidx]
            mid_path = self.fc.price_paths[0.5][:, tidx]
            hi_path = self.fc.price_paths[0.975][:, tidx]

            ax.fill_between(days, lo_path, hi_path, color=_PALETTE["band"], alpha=0.7, label="95% CI")
            ax.plot(days, mid_path, color=_PALETTE["mid"], linewidth=1.8, label="Median")
            ax.axhline(cur, color="gray", linewidth=1, linestyle=":", label="Current")

            name = self._meta_map.loc[ticker, "name"] if ticker in self._meta_map.index else ticker
            ax.set_title(f"{ticker}\n{name[:28]}", fontsize=8, fontweight="bold")
            ax.set_xlabel("Trading Days", fontsize=7)
            ax.set_ylabel("Price (USD)", fontsize=7)
            ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:.0f}"))
            ax.tick_params(labelsize=7)
            sns.despine(ax=ax)

        handles, labels_l = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels_l, loc="upper right", fontsize=8)
        fig.suptitle(f"{label} {n} Assets — 21-Day Price Forecast", fontsize=12,
                     fontweight="bold", color=_PALETTE["primary"])
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    def _volatility_ranking(self, pdf: PdfPages) -> None:
        vols = self.fc.sigma.block_volatilities()  # sub-industry -> mean variance
        vol_series = pd.Series(vols).sort_values(ascending=False)

        n_show = min(20, len(vol_series))
        top_vol = vol_series.head(n_show)
        bot_vol = vol_series.tail(n_show).sort_values()

        # Map sub-industry blocks to sector for the sector-level chart
        meta = self.fc.metadata
        if not meta.empty and "industry" in meta.columns and "sector" in meta.columns:
            ind_to_sec = dict(zip(meta["industry"], meta["sector"]))
        else:
            ind_to_sec = {}

        sector_vols: dict[str, list[float]] = {}
        for industry, vol in vols.items():
            sector = ind_to_sec.get(industry, "Unknown")
            sector_vols.setdefault(sector, []).append(vol)
        sector_avg = pd.Series({s: np.mean(v) for s, v in sector_vols.items()}).sort_values(ascending=False)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle("Volatility Rankings  (trace(Σ_k) / block size)", fontsize=13,
                     fontweight="bold", color=_PALETTE["primary"])

        # Top 20 sub-industries
        self._horizontal_bar(axes[0], top_vol, "Top 20 Sub-Industries (highest vol)",
                             color=_PALETTE["low"])
        self._horizontal_bar(axes[1], bot_vol, "Bottom 20 Sub-Industries (lowest vol)",
                             color=_PALETTE["high"])
        self._horizontal_bar(axes[2], sector_avg, "Sectors (avg volatility)",
                             color=_PALETTE["accent"])

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    def _subindustry_covariance(self, pdf: PdfPages) -> None:
        try:
            full = self.fc.sigma.get_full_matrix().numpy()
        except Exception as e:
            logger.warning(f"Could not get full covariance matrix: {e}")
            return

        n = full.shape[0]
        fig, ax = plt.subplots(figsize=(10, 9))

        # Downsample for visualization if too large
        if n > 300:
            step = max(1, n // 300)
            full = full[::step, ::step]

        cmap = sns.diverging_palette(220, 20, as_cmap=True)
        vmax = np.abs(full).max()
        sns.heatmap(full, ax=ax, cmap=cmap, center=0, vmin=-vmax, vmax=vmax,
                    xticklabels=False, yticklabels=False, cbar_kws={"label": "Covariance"})
        ax.set_title("Covariance Matrix (block-diagonal by GICS sub-industry)",
                     fontsize=11, fontweight="bold", color=_PALETTE["primary"])
        ax.set_xlabel("Assets (ordered by sub-industry)")
        ax.set_ylabel("Assets (ordered by sub-industry)")

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    def _sector_covariance(self, pdf: PdfPages) -> None:
        meta = self.fc.metadata
        if meta.empty or "sector" not in meta.columns:
            return

        sectors = sorted(meta["sector"].dropna().unique().tolist())
        tickers = self.fc.tickers
        ticker_to_sector = dict(zip(meta["ticker"], meta["sector"]))
        asset_sectors = [ticker_to_sector.get(t, "Unknown") for t in tickers]

        try:
            sector_cov = self.fc.sigma.sector_covariance_matrix(asset_sectors, sectors)
        except Exception as e:
            logger.warning(f"Could not build sector covariance matrix: {e}")
            return

        fig, ax = plt.subplots(figsize=(10, 8))
        cmap = sns.diverging_palette(220, 20, as_cmap=True)
        vmax = np.abs(sector_cov).max()
        sns.heatmap(sector_cov, ax=ax, cmap=cmap, center=0, vmin=-vmax, vmax=vmax,
                    xticklabels=sectors, yticklabels=sectors, annot=True, fmt=".2e",
                    annot_kws={"size": 7}, cbar_kws={"label": "Avg Covariance"})
        plt.xticks(rotation=40, ha="right", fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        ax.set_title("Sector-Level Covariance (averaged within/across sectors)",
                     fontsize=11, fontweight="bold", color=_PALETTE["primary"])
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _horizontal_bar(ax, series: pd.Series, title: str, color: str) -> None:
        y_pos = np.arange(len(series))
        ax.barh(y_pos, series.values, color=color, alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([s[:35] for s in series.index], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Variance", fontsize=8)
        ax.set_title(title, fontsize=9, fontweight="bold")
        sns.despine(ax=ax)
