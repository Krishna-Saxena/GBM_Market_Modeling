"""
Asset universe definition.
S&P 500 + Nasdaq-100 (fetched dynamically) + curated Nasdaq tech/growth stocks + commodities ETFs.
Macro indicator series IDs for FRED.
"""

import pandas as pd
import requests
import logging

logger = logging.getLogger(__name__)

headers = {'User-Agent': 'Mozilla/5.0'}

# ---------------------------------------------------------------------------
# Commodity ETFs (long history, liquid, available in yfinance)
# ---------------------------------------------------------------------------
COMMODITY_TICKERS: dict[str, str] = {
    "Gold": "GLD",
    "Silver": "SLV",
    "Oil": "USO",
    "Natural Gas": "UNG",
    "Copper": "CPER",
    "Corn": "CORN",
    "Wheat": "WEAT",
    "Coffee": "JO",
    "Cotton": "BAL",
    "Soybeans": "SOYB",
    "Platinum": "PPLT",
    "Palladium": "PALL",
    "Lumber/Timber": "CUT",
    "Steel": "SLX",
    "Broad Commodities": "DJP",
}

# ---------------------------------------------------------------------------
# FRED macro series (series_id -> human label)
# Monthly/quarterly series are forward-filled to daily in the fetcher.
# ---------------------------------------------------------------------------
MACRO_SERIES: dict[str, str] = {
    "CPIAUCSL": "CPI",              # monthly
    "FEDFUNDS": "FedFundsRate",     # monthly
    "GS10": "Treasury10Y",          # daily
    "UNRATE": "UnemploymentRate",   # monthly
    "VIXCLS": "VIX",                # daily
    "PPIACO": "PPI",                # monthly
    "M2SL": "M2MoneySupply",        # monthly
    "T10Y2Y": "YieldCurveSpread",   # daily
    "DCOILWTICO": "WTIOilPrice",    # daily
    "UMCSENT": "ConsumerSentiment", # monthly
}

# ---------------------------------------------------------------------------
# Curated additional Nasdaq-listed tech/growth stocks (beyond S&P 500 / Nasdaq-100)
# Selected to cover: cloud/SaaS, semiconductors, biotech, fintech, cybersecurity, AI
# ---------------------------------------------------------------------------
EXTRA_NASDAQ: list[str] = [
    # Cloud / SaaS
    "DDOG", "SNOW", "MDB", "CFLT", "ZI", "GTLB", "BILL", "PCOR", "SMAR",
    "JAMF", "PD", "NCNO", "FIVN", "QTWO", "PCTY", "SPSC", "TOST", "BRZE",
    "MNDY", "IOT", "APP", "APPN", "ESTC", "FSLY", "TASK",
    # Semiconductors (smaller / mid-cap)
    "RMBS", "CRUS", "SITM", "LSCC", "AMBA", "FORM", "AEIS", "POWI",
    "DIOD", "MTSI", "VIAV", "COHU", "ACMR", "ONTO", "UCTT", "ICHR",
    "KLIC", "MKSI", "EGAN", "IPGP",
    # Biotech / Life Sciences
    "RXRX", "NNOX", "TNDM", "IOVA", "FATE", "BEAM", "EDIT", "NTLA",
    "PACB", "NTRA", "RGEN", "NKTR", "PTGX", "MIRM", "VERV", "DNLI",
    "PRME", "ACMR", "MRUS", "IMVT",
    # Fintech
    "AFRM", "UPST", "LSPD", "NRDS", "LPRO", "OPEN", "STNE",
    # E-commerce / Consumer Tech
    "CHWY", "PRTS", "OSTK", "W",
    # Cybersecurity
    "S", "QLYS", "RPD", "OSPN", "CYBR", "SAIL",
    # AI / Data / Analytics
    "AI", "BBAI", "SOUN", "PRCT", "GTLB",
    # Communication / Media / Other
    "ROKU", "ZM", "SPOT", "LMND", "ROOT",
]


def fetch_sp500_tickers() -> list[str]:
    """Fetch current S&P 500 constituents from Wikipedia."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", storage_options=headers)
        df = tables[0]
        tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        logger.info(f"Fetched {len(tickers)} S&P 500 tickers from Wikipedia.")
        return tickers
    except Exception as e:
        logger.warning(f"Failed to fetch S&P 500 from Wikipedia: {e}. Using fallback list.")
        return _SP500_FALLBACK


def fetch_nasdaq100_tickers() -> list[str]:
    """Fetch current Nasdaq-100 constituents from Wikipedia."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/Nasdaq-100", storage_options=headers)
        # Find the table that has a 'Ticker' or 'Symbol' column
        for df in tables:
            cols = [c.lower() for c in df.columns]
            if "ticker" in cols or "symbol" in cols:
                col = "Ticker" if "Ticker" in df.columns else "Symbol"
                tickers = df[col].str.replace(".", "-", regex=False).tolist()
                logger.info(f"Fetched {len(tickers)} Nasdaq-100 tickers from Wikipedia.")
                return tickers
        raise ValueError("No suitable table found")
    except Exception as e:
        logger.warning(f"Failed to fetch Nasdaq-100 from Wikipedia: {e}. Using fallback list.")
        return _NDX_FALLBACK


def get_equity_universe() -> list[str]:
    """
    Return deduplicated list of equity tickers: S&P 500 + Nasdaq-100 + curated extras.
    Order: S&P 500 first, then new Nasdaq-100 additions, then curated extras.
    """
    sp500 = fetch_sp500_tickers()
    ndx = fetch_nasdaq100_tickers()
    sp500_set = set(sp500)
    ndx_new = [t for t in ndx if t not in sp500_set]
    extras = [t for t in EXTRA_NASDAQ if t not in sp500_set and t not in set(ndx)]
    universe = sp500 + ndx_new + extras
    # Deduplicate preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for t in universe:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    logger.info(f"Total equity universe: {len(deduped)} tickers.")
    return deduped


def get_commodity_tickers() -> dict[str, str]:
    return COMMODITY_TICKERS


def get_macro_series() -> dict[str, str]:
    return MACRO_SERIES


# ---------------------------------------------------------------------------
# Small fallback lists (used if Wikipedia is unreachable)
# ---------------------------------------------------------------------------
_SP500_FALLBACK: list[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "BRK-B",
    "UNH", "LLY", "JPM", "V", "XOM", "MA", "AVGO", "JNJ", "PG", "HD",
    "COST", "MRK", "CVX", "ABBV", "ORCL", "CRM", "BAC", "NFLX", "AMD",
    "KO", "WMT", "PEP", "TMO", "ACN", "MCD", "ADBE", "CSCO", "LIN", "DHR",
    "TXN", "NEE", "ABT", "NKE", "PM", "INTC", "QCOM", "COP", "AMGN", "IBM",
    "RTX", "HON", "UPS", "CAT", "BA", "GE", "LOW", "AMAT", "SPGI", "SBUX",
    "NOW", "BLK", "INTU", "MDLZ", "AXP", "GS", "MS", "DE", "ISRG", "ADI",
    "LRCX", "BKNG", "MMC", "SYK", "REGN", "ZTS", "CB", "VRTX", "CI", "KLAC",
    "MO", "DUK", "SO", "D", "PLD", "AMT", "EQIX", "CCI", "WELL", "PSA",
    "SPG", "O", "AVB", "EQR", "VTR", "ARE", "MAA", "UDR", "ESS", "CPT",
    "WFC", "USB", "TFC", "PNC", "C", "COF", "STT", "BK", "MTB", "CFG",
    "F", "GM", "TM", "STLA", "HMC", "RIVN", "LCID", "NKLA",
]

_NDX_FALLBACK: list[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "COST",
    "ASML", "NFLX", "AMD", "ADBE", "QCOM", "INTC", "TXN", "INTU", "MU",
    "AMAT", "LRCX", "KLAC", "MRVL", "CDNS", "SNPS", "PANW", "CRWD", "FTNT",
    "ZS", "OKTA", "DDOG", "NET", "SNOW", "TEAM", "WDAY", "NOW", "CRM",
    "PYPL", "MELI", "BIDU", "JD", "PDD", "NTES", "BABA",
]
