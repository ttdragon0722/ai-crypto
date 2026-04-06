"""
fetch_bybit_data.py
-------------------
Fetch historical OHLCV data from Bybit via ccxt.
Supports multiple symbols and timeframes.
Saves output as Parquet (default) or CSV under data/cache/.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import ccxt
import pandas as pd
import yaml


_OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def _load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _exchange_factory(exchange_id: str) -> ccxt.Exchange:
    """Build a ccxt exchange instance (no credentials needed for public data)."""
    exchange_cls = getattr(ccxt, exchange_id)
    return exchange_cls({"enableRateLimit": True})


def fetch_ohlcv(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    since_ms: int,
    until_ms: Optional[int],
    limit: int = 1000,
) -> pd.DataFrame:
    """
    Fetch all available OHLCV candles for one symbol between since and until.
    Uses timestamp-driven pagination — safe against exchanges that cap per-request rows.

    Parameters
    ----------
    exchange : ccxt.Exchange
    symbol   : e.g. "BTC/USDT"
    timeframe: e.g. "15m"
    since_ms : start epoch in milliseconds
    until_ms : end epoch in milliseconds (None = now)
    limit    : candles per request (exchange max; Bybit = 1000)

    Returns
    -------
    pd.DataFrame with columns [open, high, low, close, volume], DatetimeIndex (UTC)
    """
    # Treat "now" as a concrete timestamp so the loop has a stable target
    effective_until_ms = until_ms if until_ms else int(time.time() * 1000)

    # One timeframe step in ms — used to advance the cursor
    _tf_ms = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000,
        "15m": 900_000, "30m": 1_800_000,
        "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
    }
    step_ms = _tf_ms.get(timeframe, 900_000)

    all_rows: list[list] = []
    current_since = since_ms
    prev_last_ts: int = -1

    while current_since < effective_until_ms:
        rows = exchange.fetch_ohlcv(
            symbol, timeframe=timeframe, since=current_since, limit=limit
        )
        if not rows:
            break

        all_rows.extend(rows)
        last_ts: int = rows[-1][0]

        # Guard: no forward progress (exchange returned stale data)
        if last_ts <= prev_last_ts:
            break
        prev_last_ts = last_ts

        if last_ts >= effective_until_ms:
            break

        # Advance cursor by one step past the last received candle
        current_since = last_ts + step_ms
        time.sleep(max(exchange.rateLimit / 1000, 0.2))

    if not all_rows:
        return pd.DataFrame(columns=_OHLCV_COLUMNS[1:])

    df = pd.DataFrame(all_rows, columns=_OHLCV_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="first")]

    # Trim to requested range
    req_start = pd.Timestamp(since_ms, unit="ms", tz="UTC")
    req_end = pd.Timestamp(effective_until_ms, unit="ms", tz="UTC")
    df = df[(df.index >= req_start) & (df.index <= req_end)]

    return df


def _save(df: pd.DataFrame, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        df.to_parquet(path)
    else:
        df.to_csv(path)


def _load(path: Path, fmt: str) -> pd.DataFrame:
    if fmt == "parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def _to_ccxt(symbol: str) -> str:
    """Convert "BTCUSDT" → "BTC/USDT" for ccxt."""
    return f"{symbol[:-4]}/{symbol[-4:]}" if symbol.endswith("USDT") else symbol


def _get_exchange(existing: Optional[ccxt.Exchange], exchange_id: str) -> ccxt.Exchange:
    """Return existing exchange instance or create a new one (lazy init)."""
    if existing is not None:
        return existing
    ex = _exchange_factory(exchange_id)
    ex.load_markets()
    return ex


def fetch_all_symbols(
    config_path: str | Path = "configs/data_config.yaml",
    symbols: Optional[list[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    timeframe: Optional[str] = None,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV for symbols from Bybit and cache to disk.

    Already-cached files are loaded from disk and skipped (no re-download),
    unless `force=True` or the request period extends beyond the cached range.

    Parameters
    ----------
    config_path : path to data_config.yaml
    symbols     : override symbol list (e.g. ["BTCUSDT", "ETHUSDT"]); None = use config
    start       : override start date (e.g. "2024-01-01"); None = use config
    end         : override end date (e.g. "2025-01-01"); None = use config (null = now)
    timeframe   : override timeframe; None = use config
    force       : re-download even if cache exists (default False)

    Returns
    -------
    dict mapping symbol → pd.DataFrame
    """
    config = _load_config(config_path)
    exchange: Optional[ccxt.Exchange] = None  # lazy-init; skip if all cached

    timeframe = timeframe or config["timeframe"]
    limit: int = config.get("limit", 1000)
    fmt: str = config["storage"]["format"]
    cache_dir = Path(config["storage"]["dir"])

    start_str: str = start or config["history"]["start"]
    end_str: Optional[str] = end if end is not None else config["history"].get("end")

    since_ms = int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
    until_ms: Optional[int] = (
        int(pd.Timestamp(end_str, tz="UTC").timestamp() * 1000) if end_str else None
    )

    symbol_list = symbols if symbols is not None else config["symbols"]
    results: dict[str, pd.DataFrame] = {}

    for raw_symbol in symbol_list:
        ext = "parquet" if fmt == "parquet" else "csv"
        save_path = cache_dir / f"{raw_symbol}_{timeframe}.{ext}"

        # ── 快取命中：直接讀取 ──────────────────────────────────────────
        if not force and save_path.exists():
            cached = _load(save_path, fmt)
            cached_start = cached.index[0]
            cached_end = cached.index[-1]

            req_start = pd.Timestamp(since_ms, unit="ms", tz="UTC")
            req_end = (
                pd.Timestamp(until_ms, unit="ms", tz="UTC")
                if until_ms else pd.Timestamp.utcnow().tz_localize("UTC")
            )

            # 快取完全覆蓋請求區間 → 直接回傳
            if cached_start <= req_start and cached_end >= req_end - pd.Timedelta(minutes=10):
                print(f"[cache] {raw_symbol} @ {timeframe}  ({len(cached)} candles, "
                      f"{cached_start.date()} → {cached_end.date()})  ✓ skipped")
                results[raw_symbol] = cached
                continue

            # 快取部分覆蓋：只補抓尾端缺口
            if cached_end < req_end and cached_start <= req_start:
                gap_since = int(cached_end.timestamp() * 1000) + 1
                print(f"[fetch] {raw_symbol} @ {timeframe}  extending cache "
                      f"from {cached_end.date()} …")
                exchange = _get_exchange(exchange, config["exchange"])
                ccxt_symbol = _to_ccxt(raw_symbol)
                new_df = fetch_ohlcv(exchange, ccxt_symbol, timeframe, gap_since, until_ms, limit)
                if not new_df.empty:
                    merged = pd.concat([cached, new_df])
                    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                    _save(merged, save_path, fmt)
                    print(f"  → {len(new_df)} new candles appended  (total {len(merged)})")
                    results[raw_symbol] = merged
                else:
                    print(f"  → no new candles")
                    results[raw_symbol] = cached
                continue

        # ── 快取不存在或 force=True：全量下載 ──────────────────────────
        exchange = _get_exchange(exchange, config["exchange"])
        ccxt_symbol = _to_ccxt(raw_symbol)
        print(f"[fetch] {raw_symbol} @ {timeframe}  downloading "
              f"{start_str} → {end_str or 'now'} …")
        df = fetch_ohlcv(exchange, ccxt_symbol, timeframe, since_ms, until_ms, limit)
        print(f"  → {len(df)} candles  ({df.index[0].date()} → {df.index[-1].date()})")
        _save(df, save_path, fmt)
        print(f"  → saved to {save_path}")
        results[raw_symbol] = df

    return results


def load_cached(
    symbol: str,
    timeframe: str,
    cache_dir: str | Path = "data/cache",
    fmt: str = "parquet",
) -> pd.DataFrame:
    """Load previously cached OHLCV from disk."""
    cache_dir = Path(cache_dir)
    ext = "parquet" if fmt == "parquet" else "csv"
    path = cache_dir / f"{symbol}_{timeframe}.{ext}"

    if not path.exists():
        raise FileNotFoundError(
            f"No cached data found at {path}. "
            f"Run: python main.py download --symbols {symbol}"
        )

    return _load(path, fmt)


if __name__ == "__main__":
    import argparse as _ap
    _p = _ap.ArgumentParser()
    _p.add_argument("--config", default="configs/data_config.yaml")
    _p.add_argument("--symbols", nargs="+", default=None)
    _p.add_argument("--start", default=None)
    _p.add_argument("--end", default=None)
    _p.add_argument("--timeframe", default=None)
    _a = _p.parse_args()
    fetch_all_symbols(_a.config, _a.symbols, _a.start, _a.end, _a.timeframe)
