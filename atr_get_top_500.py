#!/usr/bin/env python3
"""
500ATR - Universe Builder (AWS-ready)

Build an ATR%-ranked trading universe from a NASDAQ-listed symbols file,
write outputs to S3 (or local) for downstream scanning.

Inputs:
- NASDAQ_list.csv (pipe-delimited) with at least a 'Symbol' column

Outputs:
- s3://<bucket>/<prefix>/universe/raw/atr_universe_full_<YYYYMMDD>.csv
- s3://<bucket>/<prefix>/universe/raw/atr_top500_<YYYYMMDD>.csv
- s3://<bucket>/<prefix>/control/latest_universe.txt     (points to latest top500 key)

Notes:
- Designed to run in AWS Lambda or anywhere.
- Configuration via environment variables; sensible defaults for local use.
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import yfinance as yf

try:
    import boto3  # optional for local runs
except Exception:  # pragma: no cover
    boto3 = None


# -------------------- CONFIG --------------------

@dataclass(frozen=True)
class Config:
    # Data source
    nasdaq_file: Path = Path(os.getenv("NASDAQ_FILE", "/tmp/NASDAQ_list.csv"))
    # NASDAQ Trader's own directory (ftp.nasdaqtrader.com) blocks connections from AWS
    # IP ranges, so this defaults to a community-maintained GitHub mirror instead, which
    # publishes the same underlying NASDAQ screener data as JSON (symbol + name fields).
    nasdaq_url: str = os.getenv(
        "NASDAQ_URL",
        "https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main/nasdaq/nasdaq_full_tickers.json",
    )

    # Universe build params
    lookback_period: str = os.getenv("LOOKBACK_PERIOD", "90d")
    atr_length: int = int(os.getenv("ATR_LENGTH", "14"))
    min_price: float = float(os.getenv("MIN_PRICE", "5.0"))
    min_bars: int = int(os.getenv("MIN_BARS", "19"))  # default: ATR_LENGTH + 5-ish
    polite_sleep_seconds: float = float(os.getenv("POLITE_SLEEP_SECONDS", "0.01"))

    # Output mode
    out_mode: str = os.getenv("OUT_MODE", "s3").lower()  # "s3" or "local"

    # Local output directory (if OUT_MODE=local)
    out_dir: Path = Path(os.getenv("OUT_DIR", "."))

    # S3 output (if OUT_MODE=s3)
    s3_bucket: str = os.getenv("S3_BUCKET", "")
    s3_prefix: str = os.getenv("S3_PREFIX", "500atr").strip("/")

    # Always-include symbols (comma-separated)
    always_include_csv: str = os.getenv(
        "ALWAYS_INCLUDE",
        "SPY,QQQ,IWM,GLD,IAU,SGOL,PHYS,SLV",
    )


def utc_datestr() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def always_include_list(cfg: Config) -> list[str]:
    return [s.strip().upper() for s in cfg.always_include_csv.split(",") if s.strip()]


def fetch_nasdaq_list(cfg: Config) -> None:
    """
    Download the current NASDAQ symbol list to cfg.nasdaq_file, converting to the
    pipe-delimited Symbol|Security Name format build_raw_universe_from_nasdaq expects.
    Skipped if NASDAQ_URL is unset (falls back to a pre-supplied file).
    """
    if not cfg.nasdaq_url:
        return

    resp = requests.get(cfg.nasdaq_url, timeout=30)
    resp.raise_for_status()

    records = resp.json()
    rows = [
        f"{r.get('symbol', '').strip().upper()}|{r.get('name', '').strip()}"
        for r in records
        if r.get("symbol")
    ]
    out_text = "Symbol|Security Name\n" + "\n".join(rows) + "\n"

    cfg.nasdaq_file.parent.mkdir(parents=True, exist_ok=True)
    cfg.nasdaq_file.write_text(out_text, encoding="utf-8")
    print(f"Fetched NASDAQ symbol list → {cfg.nasdaq_file} ({len(rows)} symbols)")


# -------------------- IO HELPERS --------------------

def require_s3(cfg: Config):
    if cfg.out_mode != "s3":
        return
    if not cfg.s3_bucket:
        raise ValueError("OUT_MODE=s3 requires S3_BUCKET env var.")
    if boto3 is None:
        raise RuntimeError("boto3 is required for S3 output mode.")


def write_df_local(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_text_local(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_df_s3(df: pd.DataFrame, bucket: str, key: str) -> None:
    require = boto3.client("s3")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    require.put_object(Bucket=bucket, Key=key, Body=csv_bytes)


def write_text_s3(text: str, bucket: str, key: str) -> None:
    require = boto3.client("s3")
    require.put_object(Bucket=bucket, Key=key, Body=text.encode("utf-8"))


def put_outputs(cfg: Config, full_df: pd.DataFrame, top_df: pd.DataFrame) -> dict[str, str]:
    """
    Returns a dict of output locations (local paths or S3 keys).
    """
    date_tag = utc_datestr()

    full_name = f"atr_universe_full_{date_tag}.csv"
    top_name = f"atr_top500_{date_tag}.csv"

    if cfg.out_mode == "local":
        full_path = cfg.out_dir / full_name
        top_path = cfg.out_dir / top_name
        latest_path = cfg.out_dir / "latest_universe.txt"

        write_df_local(full_df, full_path)
        write_df_local(top_df, top_path)
        write_text_local(top_name, latest_path)

        return {
            "full": str(full_path),
            "top": str(top_path),
            "latest": str(latest_path),
        }

    # S3 mode
    require_s3(cfg)
    full_key = f"{cfg.s3_prefix}/universe/raw/{full_name}"
    top_key = f"{cfg.s3_prefix}/universe/raw/{top_name}"
    latest_key = f"{cfg.s3_prefix}/control/latest_universe.txt"

    write_df_s3(full_df, cfg.s3_bucket, full_key)
    write_df_s3(top_df, cfg.s3_bucket, top_key)
    write_text_s3(top_key, cfg.s3_bucket, latest_key)  # store key pointer, not filename

    return {"full": full_key, "top": top_key, "latest": latest_key}


# -------------------- CORE LOGIC --------------------

def build_raw_universe_from_nasdaq(cfg: Config) -> pd.DataFrame:
    """
    Read NASDAQ_list.csv (pipe-delimited) and return a cleaned universe with a 'Symbol' column.
    """
    if not cfg.nasdaq_file.exists():
        raise FileNotFoundError(
            f"Missing {cfg.nasdaq_file}. Provide NASDAQ_list.csv or set NASDAQ_FILE."
        )

    df = pd.read_csv(cfg.nasdaq_file, sep="|")
    df.columns = [c.strip() for c in df.columns]

    if "Symbol" not in df.columns:
        raise ValueError("NASDAQ_list.csv must have a 'Symbol' column")

    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()

    if "Test Issue" in df.columns:
        df = df[df["Test Issue"] != "Y"]

    if "Security Name" in df.columns:
        junk_keywords = [
            "Warrant", "Warrants", "Unit", "Units", "Right", "Rights",
            "Preferred", "Preference", "Depositary Share", "Notes",
        ]
        pat = "|".join(junk_keywords)
        df = df[~df["Security Name"].str.contains(pat, case=False, na=False)]

    df = df.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)
    return df[["Symbol"]]


def true_range(ohlc: pd.DataFrame) -> pd.Series:
    high = ohlc["High"]
    low = ohlc["Low"]
    close = ohlc["Close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(ohlc: pd.DataFrame, length: int) -> pd.Series:
    tr = true_range(ohlc)
    return tr.ewm(alpha=1 / length, adjust=False).mean()


def fetch_ohlcv(symbol: str, period: str) -> Optional[pd.DataFrame]:
    """
    Fetch daily OHLCV for a single symbol; returns None on failure.
    """
    try:
        df = yf.download(
            symbol,
            period=period,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,  # more predictable in Lambda
        )
        if df is None or df.empty:
            return None

        # yfinance sometimes returns MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(df.columns):
            return None

        # Ensure we have standard column names / types
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception:
        return None


def build_atr_universe(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = build_raw_universe_from_nasdaq(cfg)
    symbols = raw["Symbol"].tolist()
    total = len(symbols)

    min_bars = max(cfg.min_bars, cfg.atr_length + 5)

    rows: list[dict] = []

    for i, sym in enumerate(symbols, start=1):
        if i % 200 == 0:
            print(f"Processed {i}/{total}")

        ohlc = fetch_ohlcv(sym, cfg.lookback_period)
        if ohlc is None or len(ohlc) < min_bars:
            continue

        close = float(ohlc["Close"].iloc[-1])
        if close < cfg.min_price:
            continue

        ohlc = ohlc.copy()
        ohlc["ATR"] = atr(ohlc, cfg.atr_length)
        atr_val = float(ohlc["ATR"].iloc[-1])

        if atr_val <= 0 or close <= 0:
            continue

        rows.append(
            {
                "symbol": sym,
                "close": close,
                "atr": atr_val,
                "atr_pct": atr_val / close,
            }
        )

        if cfg.polite_sleep_seconds > 0:
            time.sleep(cfg.polite_sleep_seconds)

    if not rows:
        raise RuntimeError("No symbols passed ATR universe filters.")

    full_df = (
        pd.DataFrame(rows)
        .sort_values("atr_pct", ascending=False)
        .reset_index(drop=True)
    )

    # Build Top 500
    top_df = full_df.head(500).copy()
    top_symbols = set(top_df["symbol"].tolist())

    # Pinned symbols
    for pinned in always_include_list(cfg):
        if pinned in top_symbols:
            continue
        match = full_df[full_df["symbol"] == pinned]
        if not match.empty:
            top_df = pd.concat([top_df, match], ignore_index=True)
        else:
            top_df = pd.concat(
                [top_df, pd.DataFrame([{"symbol": pinned, "close": None, "atr": None, "atr_pct": None}])],
                ignore_index=True,
            )
        top_symbols.add(pinned)

    top_df = (
        top_df.sort_values("atr_pct", ascending=False)
        .drop_duplicates(subset=["symbol"])
        .reset_index(drop=True)
    )

    # Output format that downstream scanner expects
    final_universe = top_df[["symbol"]].rename(columns={"symbol": "SYMBOL"})

    return full_df, final_universe


# -------------------- ENTRYPOINTS --------------------

def lambda_handler(event, context):
    """
    AWS Lambda entrypoint.

    Required env vars (S3 mode):
    - OUT_MODE=s3
    - S3_BUCKET=<bucket>
    Optional:
    - S3_PREFIX=500atr
    - NASDAQ_FILE=NASDAQ_list.csv  (must be packaged with function or provided via /tmp download)
    """
    cfg = Config()
    print(f"Config: OUT_MODE={cfg.out_mode} S3_BUCKET={cfg.s3_bucket} S3_PREFIX={cfg.s3_prefix}")

    fetch_nasdaq_list(cfg)
    full_df, top_df = build_atr_universe(cfg)
    outputs = put_outputs(cfg, full_df, top_df)

    return {
        "statusCode": 200,
        "outputs": outputs,
        "counts": {"full": int(len(full_df)), "top": int(len(top_df))},
        "date_utc": utc_datestr(),
    }


def main() -> int:
    cfg = Config()
    try:
        fetch_nasdaq_list(cfg)
        full_df, top_df = build_atr_universe(cfg)
        outputs = put_outputs(cfg, full_df, top_df)
        print(f"Wrote outputs: {outputs}")
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())