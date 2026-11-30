import pandas as nplib
import numpy as np
import pandas as pd
import yfinance as yf


USD_SUFFIXES = {
    "GBP": "GBPUSD=X",
    "EUR": "EURUSD=X",
    "CAD": "CADUSD=X",
    "JPY": "JPYUSD=X",
    "AUD": "AUDUSD=X",
    "CHF": "CHFUSD=X",
}


def fetch_fx_rates_to_usd() -> dict[str, float]:
    """Fetch live USD conversion rates; keys are units of currency per USD value."""
    symbols = list(USD_SUFFIXES.values())
    try:
        raw = yf.download(symbols, period="5d", progress=False, auto_adjust=False, multi_level_index=False)
    except Exception:
        raw = pd.DataFrame()

    rates = {"USD": 1.0}
    for currency, symbol in USD_SUFFIXES.items():
        rate = np.nan
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                values = raw[symbol]["Close"]
            elif len(symbols) == 1:
                values = raw["Close"]
            elif symbol in raw.columns:
                values = raw[symbol]
            else:
                values = raw.get("Close", pd.Series(dtype=float))
            values = pd.to_numeric(values, errors="coerce").dropna()
            if not values.empty:
                rate = float(values.iloc[-1])
        except Exception:
            rate = np.nan
        if np.isfinite(rate) and rate > 0:
            rates[currency] = rate
    return rates


def clean(df: pd.DataFrame):
    if df is None:
        df = pd.DataFrame()

    expected = [
        "ticker", "currency", "financial_currency", "market_cap", "free_cashflow",
        "pe", "gross_margin", "debt_to_equity", "rev_growth", "rsi_14",
        "off_52w_high", "close_price",
    ]
    work = df.copy() if not df.empty else pd.DataFrame(columns=expected)
    for column in expected:
        if column not in work:
            work[column] = np.nan

    rates = fetch_fx_rates_to_usd()

    def usd_per_unit(currency):
        currency = str(currency).upper() if pd.notna(currency) else ""
        if currency in ("GBP", "GBP", "GBp"):
            return rates.get("GBP", 1.0)
        if currency == "GBp":
            return 0.01 * rates.get("GBP", 1.0)
        return rates.get(currency, 1.0)

    trading_currency = work["currency"].fillna(work["financial_currency"])
    financial_currency = work["financial_currency"].fillna(trading_currency)

    mkt_rates = np.array([usd_per_unit(c) for c in trading_currency])
    fcf_rates = np.array([usd_per_unit(c) for c in financial_currency])

    work["market_cap"] = pd.to_numeric(work["market_cap"], errors="coerce")
    work["free_cashflow"] = pd.to_numeric(work["free_cashflow"], errors="coerce")
    work["mkt_cap_usd_m"] = work["market_cap"] * mkt_rates / 1_000_000
    work["fcf_usd_m"] = work["free_cashflow"] * fcf_rates / 1_000_000
    work["fcf_yield"] = np.where(
        work["mkt_cap_usd_m"].gt(0),
        work["fcf_usd_m"] / work["mkt_cap_usd_m"],
        np.nan,
    )

    # LSE Yahoo closes are reported in pence (GBp), not pounds.
    is_pence = trading_currency.astype(str).str.upper().eq("GBP") & work["ticker"].astype(str).str.upper().str.endswith(".L")
    work["close_price"] = pd.to_numeric(work["close_price"], errors="coerce")
    work.loc[is_pence, "close_price"] = work.loc[is_pence, "close_price"] * 0.01

    numeric_columns = ["pe", "gross_margin", "debt_to_equity", "rev_growth", "rsi_14", "off_52w_high"]
    for column in numeric_columns:
        work[column] = pd.to_numeric(work[column], errors="coerce")

    reasons = []
    for _, row in work.iterrows():
        failed = []
        if not np.isfinite(row["mkt_cap_usd_m"]):
            failed.append("missing_market_cap")
        elif not (300 <= row["mkt_cap_usd_m"] <= 5000):
            failed.append("market_cap_out_of_range")
        if not np.isfinite(row["pe"]):
            failed.append("missing_pe")
        elif not (0.1 <= row["pe"] <= 35):
            failed.append("pe_out_of_range")
        if not np.isfinite(row["fcf_usd_m"]):
            failed.append("missing_free_cashflow")
        elif row["fcf_usd_m"] <= 0:
            failed.append("free_cashflow_not_positive")
        if not np.isfinite(row["debt_to_equity"]):
            failed.append("missing_debt_to_equity")
        elif row["debt_to_equity"] > 150:
            failed.append("debt_to_equity_above_150")
        reasons.append(";".join(failed) if failed else "")

    work["reject_reason"] = reasons
    rejected = work.loc[work["reject_reason"] != ""].copy()
    clean_df = work.loc[work["reject_reason"] == ""].drop(columns=["reject_reason"]).copy()
    return clean_df, rejected
