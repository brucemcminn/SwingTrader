# scan_daily_etfs.py
import pandas as pd
import yfinance as yf
from indicators import rsi, supertrend
from datetime import datetime
from pathlib import Path

ETF_FILE = Path("etf_universe.csv")
OUT_FILE = Path("daily_etf_candidates.csv")

# --- Relative strength settings ---
RS_LOOKBACK = 50          # compare 50-trading-day returns vs SPY
RS_REQUIRED = True        # set False to disable quickly


def load_etfs() -> pd.DataFrame:
    df = pd.read_csv(ETF_FILE)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["class"] = df["class"].astype(str).str.strip().str.upper()
    return df


def download(symbol: str, period: str = "1y") -> pd.DataFrame | None:
    df = yf.download(
        symbol,
        period=period,
        interval="1d",
        progress=False,
        auto_adjust=False,
    )
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def pct_return_over(df: pd.DataFrame | None, lookback: int) -> float | None:
    """
    Simple close-to-close return over N trading days.
    Works with either 'Close' or 'close' column names.
    """
    if df is None or len(df) <= lookback:
        return None

    close_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else None)
    if close_col is None:
        return None

    start = float(df[close_col].iloc[-(lookback + 1)])
    end = float(df[close_col].iloc[-1])
    if start <= 0:
        return None
    return (end / start) - 1.0


def extract_supertrend_line(st_df: pd.DataFrame) -> pd.Series | None:
    """
    indicators.supertrend() in your project returns a DataFrame.
    This pulls out the Supertrend line column as a Series.
    """
    if st_df is None or st_df.empty:
        return None

    # Common column names
    for col in ("ST", "Supertrend", "supertrend", "STL"):
        if col in st_df.columns:
            return st_df[col]

    # Fallback: first numeric column
    num = st_df.select_dtypes(include="number")
    if num.shape[1] >= 1:
        return num.iloc[:, 0]

    return None


def process(symbol: str, etf_class: str, spy_ret: float | None) -> dict | None:
    df = download(symbol)
    if df is None or len(df) < max(100, RS_LOOKBACK + 2):
        return None

    # indicators.py expects Title Case columns: High/Low/Close
    required = {"High", "Low", "Close"}
    if not required.issubset(df.columns):
        return None

    df = df.dropna(subset=["High", "Low", "Close"]).copy()
    if len(df) < max(100, RS_LOOKBACK + 2):
        return None

    # Indicators
    df["RSI"] = rsi(df["Close"], 14)

    st_df = supertrend(df, 10, 3)
    st_line = extract_supertrend_line(st_df)
    if st_line is None:
        return None
    df["ST"] = st_line

    last = df.iloc[-1]

    close = float(last["Close"])
    st = float(last["ST"])
    rsi_val = float(last["RSI"])

    # Trend filter
    if close <= st:
        return None

    # Momentum filter
    if not (48 <= rsi_val <= 62):
        return None

    # Risk filter (distance to ST)
    risk_pct = abs(close - st) / close
    if risk_pct > 0.20:
        return None

    # Relative strength vs SPY (only if enabled)
    etf_ret = pct_return_over(df, RS_LOOKBACK)
    if RS_REQUIRED:
        if spy_ret is None or etf_ret is None:
            return None
        if etf_ret <= spy_ret:
            return None

    return {
        "symbol": symbol,
        "class": etf_class,
        "close": round(close, 2),
        "rsi": round(rsi_val, 2),
        "supertrend": round(st, 2),
        "risk_pct": round(risk_pct, 3),
        "ret_50d": None if etf_ret is None else round(etf_ret, 4),
        "spy_ret_50d": None if spy_ret is None else round(spy_ret, 4),
        "rs_vs_spy_50d": None if (etf_ret is None or spy_ret is None) else round(etf_ret - spy_ret, 4),
        "scan_time": datetime.now().isoformat(),
    }


def main():
    universe = load_etfs()

    # Precompute SPY 50-day return once
    spy_ret = None
    if RS_REQUIRED:
        spy_df = download("SPY")
        spy_ret = pct_return_over(spy_df, RS_LOOKBACK)

    results: list[dict] = []
    for _, row in universe.iterrows():
        sym = row["symbol"]
        cls = row["class"]
        res = process(sym, cls, spy_ret)
        if res:
            results.append(res)

    if results:
        out = pd.DataFrame(results).sort_values(
            ["class", "risk_pct", "rs_vs_spy_50d"],
            ascending=[True, True, False],
        )
        out.to_csv(OUT_FILE, index=False)
    else:
        pd.DataFrame(columns=[
            "symbol", "class", "close", "rsi", "supertrend", "risk_pct",
            "ret_50d", "spy_ret_50d", "rs_vs_spy_50d", "scan_time"
        ]).to_csv(OUT_FILE, index=False)


if __name__ == "__main__":
    main()
