# scan_daily_500atr.py

import os
import io
import pandas as pd
import yfinance as yf
import traceback
import boto3
import botocore

from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

from indicators import rsi, supertrend

# === S3 CONFIG ===
# If S3_BUCKET is unset, falls back to local-file mode (original behavior) for testing.
S3_BUCKET = os.getenv("S3_BUCKET", "")
S3_PREFIX = os.getenv("S3_PREFIX", "swing_trader").strip("/")
FORCE_RERUN = os.getenv("FORCE_RERUN", "").lower() == "true"

LATEST_UNIVERSE_KEY = f"{S3_PREFIX}/control/latest_universe.txt"
HISTORY_KEY = f"{S3_PREFIX}/scans/history/daily_long_candidates_top500atr.csv"
LAST_SCAN_KEY = f"{S3_PREFIX}/control/last_scan_date.txt"

s3 = boto3.client("s3") if S3_BUCKET else None

# History file (local-mode fallback)
OUT_FILE = Path("daily_long_candidates_top500atr.csv")


def _s3_get_text(key: str) -> str | None:
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=key)
        return obj["Body"].read().decode("utf-8")
    except botocore.exceptions.ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code in ("NoSuchKey", "404"):
            return None
        raise


def already_ran_today(today_str: str) -> bool:
    if not S3_BUCKET or FORCE_RERUN:
        return False
    last = _s3_get_text(LAST_SCAN_KEY)
    return last is not None and last.strip() == today_str


def mark_ran_today(today_str: str) -> None:
    if not S3_BUCKET:
        return
    s3.put_object(Bucket=S3_BUCKET, Key=LAST_SCAN_KEY, Body=today_str)


# Get symbols from the current universe (S3 pointer, or local file if S3 unset)
def get_symbols() -> list[str]:
    if S3_BUCKET:
        top500_key = _s3_get_text(LATEST_UNIVERSE_KEY)
        if not top500_key:
            raise RuntimeError(f"No universe pointer found at s3://{S3_BUCKET}/{LATEST_UNIVERSE_KEY}")
        top500_key = top500_key.strip()
        print(f"Universe pointer → s3://{S3_BUCKET}/{top500_key}")
        csv_text = _s3_get_text(top500_key)
        if csv_text is None:
            raise RuntimeError(f"Universe file missing at s3://{S3_BUCKET}/{top500_key}")
        df = pd.read_csv(io.StringIO(csv_text))
    else:
        df = pd.read_csv("atr_top500.csv")

    return df["SYMBOL"].astype(str).str.strip().tolist()

# Get OHLCV from Yahoo finance and normalize
def download_history(symbol: str, period: str = "1y") -> pd.DataFrame | None:
    df = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if df.empty:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df

# Find Supertrend, Close, RSI
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Make sure we pass a 1-D Series to rsi()
    close_col = out["Close"]
    if isinstance(close_col, pd.DataFrame):
        close_col = close_col.iloc[:, 0]

    out["rsi"] = rsi(close_col, length=14)
    out = supertrend(out, length=10, multiplier=3.0)
    return out

# Does it fit the criteria
def is_long_candidate(df: pd.DataFrame) -> bool:
    """Your first-pass daily long rules."""
    if len(df) < 40:
        return False

    last = df.iloc[-1]
    prev = df.iloc[-2]

    # Force everything to plain Python scalars
    try:
        close = float(last["Close"])
        rsi_val = float(last["rsi"])
        prev_rsi = float(prev["rsi"])
        st_val = float(last["st"])
        st_dir = int(last["st_dir"])
        high = float(last["High"])
        low = float(last["Low"])
    except Exception:
        return False

    # 1) Supertrend green (uptrend)
    if st_dir != 1:
        return False

    # 2) Price above ST line
    if close <= st_val:
        return False

    # 3) RSI in pullback zone and curling up
    if not (40 <= rsi_val <= 60):
        return False
    if rsi_val <= prev_rsi:
        return False

    # 4) Candle not an ugly bearish bar (close not in bottom 40% of range)
    if high > low:
        pos = (close - low) / (high - low)
        if pos < 0.4:
            return False

    # 5) Optional: liquidity filter – avg volume
    avg_vol = df["Volume"].tail(20).mean()
    if avg_vol < 1_000_000:  # 1M shares/day
        return False

    return True


def main():
    today_str = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")

    if already_ran_today(today_str):
        print(f"Already scanned today ({today_str}); skipping. Set FORCE_RERUN=true to override.")
        return

    symbols = get_symbols()
    print(f"Scanning {len(symbols)} top 500 symbols using ATR...")

    # Capture the run timestamp ONCE, in PST/PDT
    run_ts_pst = datetime.now(ZoneInfo("America/Los_Angeles"))

    candidates = []

    for sym in symbols:
        try:
            df = download_history(sym)
            if df is None:
                continue

            df = add_indicators(df)

            if is_long_candidate(df):
                last = df.iloc[-1]
                candidates.append(
                    {
                        "symbol": sym,
                        "close": round(float(last["Close"]), 2),
                        "rsi": round(float(last["rsi"]), 2),
                        "st": round(float(last["st"]), 2),
                        "last_bar_date": last.name.date()
                        if hasattr(last, "name")
                        else None,
                    }
                )
        except Exception:
            print(f"\n=== Full traceback for {sym} ===")
            traceback.print_exc()
            continue

    if not candidates:
        print("No candidates today with current rules.")
        mark_ran_today(today_str)
        return

    result = pd.DataFrame(candidates).sort_values("rsi")

    # Add run timestamp column in PST (Power BI will read as datetime)
    result["scan_time_pst"] = run_ts_pst

    print("\n=== Daily Long Candidates (sorted by RSI) ===")
    print(result.to_string(index=False))

    # --- Write/append results for PBI consumption ---
    if S3_BUCKET:
        existing_text = _s3_get_text(HISTORY_KEY)
        buf = io.StringIO()
        write_header = existing_text is None
        result.to_csv(buf, index=False, header=write_header)

        body = (existing_text or "") + buf.getvalue()
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=HISTORY_KEY,
            Body=body.encode("utf-8"),
            ContentType="text/csv",
        )
        print(f"\nSaved {len(result)} rows → s3://{S3_BUCKET}/{HISTORY_KEY}")
    else:
        write_header = not OUT_FILE.exists()
        result.to_csv(OUT_FILE, index=False, mode="a", header=write_header)
        print(f"\nSaved {len(result)} rows to {OUT_FILE}")

    mark_ran_today(today_str)


# --- entry point ---
if __name__ == "__main__":
    main()
