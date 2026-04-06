"""
download_data.py
----------------
CLI tool: one-command fetch for all symbols defined in data_config.yaml.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --config configs/data_config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.fetch_bybit_data import fetch_all_symbols


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Bybit OHLCV data for all configured symbols")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data_config.yaml",
        help="Path to data_config.yaml",
    )
    args = parser.parse_args()

    results = fetch_all_symbols(config_path=args.config)
    print(f"\n[done] Downloaded {len(results)} symbols:")
    for sym, df in results.items():
        print(f"  {sym}: {len(df)} candles  ({df.index[0]} → {df.index[-1]})")


if __name__ == "__main__":
    main()
