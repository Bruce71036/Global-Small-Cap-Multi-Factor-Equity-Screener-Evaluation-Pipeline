import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf


DB_PATH = Path("data/tracker.db")


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS signals (
            trade_date TEXT NOT NULL,
            ticker TEXT NOT NULL,
            rank INTEGER NOT NULL,
            score REAL,
            signal_price REAL,
            currency TEXT,
            benchmark_price REAL,
            PRIMARY KEY (trade_date, ticker)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            signal_date TEXT NOT NULL,
            ticker TEXT NOT NULL,
            horizon INTEGER NOT NULL,
            gross_return REAL,
            net_return REAL,
            benchmark_return REAL,
            alpha REAL,
            PRIMARY KEY (signal_date, ticker, horizon)
        )
    """)
    connection.commit()
    return connection


def _history_close(ticker: str, start: date, end: date) -> pd.Series:
    try:
        history = yf.download(
            ticker,
            start=(start - timedelta(days=7)).isoformat(),
            end=(end + timedelta(days=7)).isoformat(),
            progress=False,
            auto_adjust=False,
            multi_level_index=False,
        )
        if history.empty:
            return pd.Series(dtype=float)
        close = pd.to_numeric(history["Close"], errors="coerce").dropna()
        close.index = pd.to_datetime(close.index).tz_localize(None)
        return close
    except Exception:
        return pd.Series(dtype=float)


def _close_on_or_after(close: pd.Series, target: date) -> float:
    if close.empty:
        return float("nan")
    target_ts = pd.Timestamp(target)
    eligible = close.index[close.index >= target_ts]
    if len(eligible) == 0:
        eligible = close.index[-1:]
    return float(close.loc[eligible[0]])


def log_and_evaluate(top_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    connection = init_db(db_path)
    today = date.today()

    benchmark_history = _history_close("VT", today - timedelta(days=7), today)
    benchmark_price = benchmark_history.iloc[-1] if not benchmark_history.empty else float("nan")

    try:
        for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
            connection.execute(
                "INSERT OR IGNORE INTO signals "
                "(trade_date, ticker, rank, score, signal_price, currency, benchmark_price) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    today.isoformat(), str(row["ticker"]), rank,
                    float(row["composite_score"]),
                    float(row["close_price"]),
                    str(row.get("currency", "") or ""),
                    benchmark_price,
                ),
            )
        connection.commit()

        signal_rows = connection.execute(
            "SELECT trade_date, ticker, signal_price, currency FROM signals"
        ).fetchall()

        vt_history = _history_close("VT", date(2000, 1, 1), today)
        for signal_date_text, ticker, signal_price, currency in signal_rows:
            signal_date = datetime.strptime(signal_date_text, "%Y-%m-%d").date()
            age = (today - signal_date).days
            if age < 30 or signal_price in (None, 0):
                continue

            ticker_history = _history_close(ticker, signal_date, today)
            if ticker_history.empty:
                continue

            for horizon in (30, 90, 180):
                if age < horizon:
                    continue
                target = signal_date + timedelta(days=horizon)
                exit_price = _close_on_or_after(ticker_history, target)
                if pd.isna(exit_price):
                    continue

                benchmark_entry = _close_on_or_after(vt_history, signal_date)
                benchmark_exit = _close_on_or_after(vt_history, target)
                if pd.isna(benchmark_entry) or benchmark_entry == 0:
                    continue

                gross_return = exit_price / float(signal_price) - 1.0
                benchmark_return = benchmark_exit / benchmark_entry - 1.0

                friction = 0.003 if str(currency).upper() not in ("GBP", "GBp") else 0.0
                if str(ticker).upper().endswith(".L"):
                    friction += 0.020
                else:
                    friction += 0.005
                net_return = gross_return - friction
                alpha = net_return - benchmark_return

                connection.execute(
                    "INSERT OR IGNORE INTO evaluations "
                    "(signal_date, ticker, horizon, gross_return, net_return, benchmark_return, alpha) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (signal_date_text, ticker, horizon, gross_return, net_return,
                     benchmark_return, alpha),
                )
        connection.commit()
    finally:
        connection.close()
