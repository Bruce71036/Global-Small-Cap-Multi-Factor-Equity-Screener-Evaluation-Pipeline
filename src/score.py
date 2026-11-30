import numpy as np
import pandas as pd


def winsorize_and_zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    finite = values.dropna()
    if finite.empty:
        return pd.Series(np.nan, index=series.index)
    lower = float(finite.quantile(0.05))
    upper = float(finite.quantile(0.95))
    winsorized = values.clip(lower=lower, upper=upper)
    std = float(winsorized.std(ddof=0))
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=series.index)
    return (winsorized - winsorized.mean()) / std


def score(clean_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    if clean_df is None or clean_df.empty:
        return clean_df.copy() if clean_df is not None else pd.DataFrame()

    df = clean_df.copy()
    z_pe = winsorize_and_zscore(df["pe"])
    z_fcf = winsorize_and_zscore(df["fcf_yield"])
    z_margin = winsorize_and_zscore(df["gross_margin"])
    z_debt = winsorize_and_zscore(df["debt_to_equity"])
    z_growth = winsorize_and_zscore(df["rev_growth"])
    z_rsi = winsorize_and_zscore(df["rsi_14"])
    z_off = winsorize_and_zscore(df["off_52w_high"])

    df["value_score"] = 0.5 * (-z_pe) + 0.5 * z_fcf
    df["quality_score"] = 0.5 * z_margin + 0.5 * (-z_debt)
    df["growth_score"] = z_growth
    df["reversion_score"] = 0.5 * (-z_rsi) + 0.5 * (-z_off)
    df["composite_score"] = (
        0.30 * df["value_score"]
        + 0.25 * df["quality_score"]
        + 0.25 * df["growth_score"]
        + 0.20 * df["reversion_score"]
    )
    return df.sort_values("composite_score", ascending=False, na_position="last").head(top_n).copy()
