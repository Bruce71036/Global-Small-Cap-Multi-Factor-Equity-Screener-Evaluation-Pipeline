import numpy as np
import pandas as pd
import yfinance as yf


REGIONS = ["us", "gb", "de", "fr", "nl", "ch", "ca", "jp", "au"]
PER_REGION = 10
MIN_MCAP = 300_000_000
MAX_MCAP = 5_000_000_000


def safe_num(value, scale=1.0):
    try:
        number = float(value)
        return float(number * scale) if np.isfinite(number) else np.nan
    except (TypeError, ValueError, OverflowError):
        return np.nan


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    close = pd.to_numeric(close, errors="coerce")
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _screen_region(region: str) -> list[str]:
    minimum_volume = 250_000 if region == "us" else 30_000
    queries = [
        yf.EquityQuery("and", [
            yf.EquityQuery("eq", ["region", region]),
            yf.EquityQuery("btwn", ["intradaymarketcap", MIN_MCAP, MAX_MCAP]),
            yf.EquityQuery("gt", ["dayvolume", minimum_volume]),
            yf.EquityQuery("gte", ["quarterlyrevenuegrowth.quarterly", 10]),
        ]),
        yf.EquityQuery("and", [
            yf.EquityQuery("eq", ["region", region]),
            yf.EquityQuery("btwn", ["intradaymarketcap", MIN_MCAP, MAX_MCAP]),
            yf.EquityQuery("gt", ["dayvolume", minimum_volume]),
        ]),
    ]
    for query in queries:
        try:
            result = yf.screen(query, size=PER_REGION, sortField="eodvolume", sortAsc=False)
            tickers = [item["symbol"] for item in result.get("quotes", []) if item.get("symbol")]
            if tickers:
                return tickers
        except Exception:
            continue
    return []


def _download_history(tickers: list[str]) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    try:
        # Explicitly disable MultiIndex so both old and recent yfinance releases are safe.
        return yf.download(
            tickers,
            period="1y",
            progress=False,
            auto_adjust=False,
            multi_level_index=False,
        )
    except Exception:
        return pd.DataFrame()


def ingest() -> pd.DataFrame:
    """Screen liquid small-caps and return the raw fundamentals/technicals DataFrame."""
    candidates: list[str] = []
    seen: set[str] = set()
    for region in REGIONS:
        for ticker in _screen_region(region):
            if ticker not in seen:
                seen.add(ticker)
                candidates.append(ticker)

    if not candidates:
        return pd.DataFrame(columns=[
            "ticker", "currency", "financial_currency", "market_cap",
            "free_cashflow", "pe", "gross_margin", "debt_to_equity",
            "rev_growth", "rsi_14", "off_52w_high", "close_price",
        ])

    history = _download_history(candidates)
    rows = []
    for ticker in candidates:
        try:
            stock = yf.Ticker(ticker)
            info = stock.info or {}
        except Exception:
            info = {}

        ticker_history = pd.DataFrame()
        if not history.empty:
            try:
                if isinstance(history.columns, pd.MultiIndex):
                    if ticker in history.columns.get_level_values(0):
                        ticker_history = history[ticker].dropna(how="all")
                elif len(candidates) == 1 and "Close" in history:
                    ticker_history = history
                elif ticker in history.columns:
                    ticker_history = history[[ticker]].dropna(how="all")
            except Exception:
                ticker_history = pd.DataFrame()

        if ticker_history.empty:
            try:
                ticker_history = yf.download(
                    ticker,
                    period="1y",
                    progress=False,
                    auto_adjust=False,
                    multi_level_index=False,
                )
            except Exception:
                ticker_history = pd.DataFrame()

        if ticker_history.empty or "Close" not in ticker_history:
            continue

        close = pd.to_numeric(ticker_history["Close"], errors="coerce").dropna()
        if close.empty:
            continue

        rsi_14 = compute_rsi(close).iloc[-1]
        high_52w = pd.to_numeric(ticker_history.get("High", close), errors="coerce").dropna().max()
        last_close = float(close.iloc[-1])
        off_52w_high = ((last_close - high_52w) / high_52w * 100) if high_52w not in (None, 0) else np.nan

        pe = info.get("forwardPE")
        if pe is None or not np.isfinite(float(pe)):
            pe = info.get("trailingPE")

        rows.append({
            "ticker": ticker,
            "currency": info.get("currency"),
            "financial_currency": info.get("financialCurrency") or info.get("currency"),
            "market_cap": safe_num(info.get("marketCap")),
            "free_cashflow": safe_num(info.get("freeCashflow")),
            "pe": safe_num(pe),
            "gross_margin": safe_num(info.get("grossMargins"), 100),
            "debt_to_equity": safe_num(info.get("debtToEquity")),
            "rev_growth": safe_num(info.get("revenueGrowth"), 100),
            "rsi_14": safe_num(rsi_14),
            "off_52w_high": safe_num(off_52w_high),
            "close_price": last_close,
        })

    expected = [
        "ticker", "currency", "financial_currency", "market_cap", "free_cashflow",
        "pe", "gross_margin", "debt_to_equity", "rev_growth", "rsi_14",
        "off_52w_high", "close_price",
    ]
    return pd.DataFrame(rows, columns=expected)
