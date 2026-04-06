"""
read_parquet.py
---------------
讀取並印出指定 .parquet 檔案的內容。

Usage:
    python tools/read_parquet.py <path>
    python tools/read_parquet.py data/cache/BTCUSDT_15m.parquet
    python tools/read_parquet.py data/cache/BTCUSDT_15m.parquet --rows 20
    python tools/read_parquet.py data/cache/BTCUSDT_15m.parquet --tail
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def read_parquet(path: str | Path, rows: int = 10, tail: bool = False) -> None:
    path = Path(path)

    if not path.exists():
        print(f"[錯誤] 找不到檔案：{path}", file=sys.stderr)
        sys.exit(1)

    if path.suffix != ".parquet":
        print(f"[警告] 副檔名不是 .parquet：{path.suffix}")

    df = pd.read_parquet(path)

    print(f"\n{'='*60}")
    print(f"  檔案：{path}")
    print(f"  形狀：{df.shape[0]:,} 行 × {df.shape[1]} 欄")
    print(f"  欄位：{list(df.columns)}")
    if hasattr(df.index, 'min'):
        print(f"  時間：{df.index.min()}  →  {df.index.max()}")
    print(f"{'='*60}\n")

    sample = df.tail(rows) if tail else df.head(rows)
    label = "最後" if tail else "前"
    print(f"── {label} {rows} 筆 ──")
    print(sample.to_string())
    print(f"\n── 統計摘要 ──")
    print(df.describe().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="讀取並印出 .parquet 檔案內容")
    parser.add_argument("path", help=".parquet 檔案路徑")
    parser.add_argument("--rows", type=int, default=10, metavar="N",
                        help="顯示筆數（預設 10）")
    parser.add_argument("--tail", action="store_true",
                        help="顯示最後 N 筆（預設顯示前 N 筆）")
    args = parser.parse_args()

    read_parquet(args.path, args.rows, args.tail)
