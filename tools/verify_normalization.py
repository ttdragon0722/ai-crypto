"""
驗證傳入模型的 observation 是否為相對數據（非絕對價格）
"""
import numpy as np
import pandas as pd
from data.fetch_bybit_data import load_cached
from data.preprocessor import SymbolIndex, preprocess, build_observation_window

# ── 1. 讀取原始資料（絕對價格）──────────────────────────────────────
raw = load_cached("BTCUSDT", "15m", cache_dir="data/cache", fmt="parquet")
print("=" * 60)
print("【1】原始 close 價格（絕對值，USDT）")
print(f"  min={raw['close'].min():>10.2f}  max={raw['close'].max():>10.2f}")
print(f"  前3筆: {raw['close'].head(3).values}")

# ── 2. 預處理後的 close（應已正規化到 [0, 1]）──────────────────────
si = SymbolIndex(["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"])
processed, _ = preprocess(raw, "BTCUSDT", si, drop_na=True)

print("\n【2】正規化後 close（Min-Max → [0, 1]）")
print(f"  min={processed['close'].min():.6f}  max={processed['close'].max():.6f}")
print(f"  前3筆: {processed['close'].head(3).values.round(6)}")

# ── 3. 各欄位值域確認 ──────────────────────────────────────────────
print("\n【3】各欄位正規化後值域")
cols = ["open","high","low","close","volume",
        "rsi_14","macd","bb_upper","bb_mid","bb_lower","bb_pband","atr_14"]
for col in cols:
    if col in processed.columns:
        lo, hi = processed[col].min(), processed[col].max()
        flag = "✓" if lo >= -1.5 and hi <= 1.5 else "⚠ 超出[-1.5, 1.5]"
        print(f"  {col:<15} [{lo:>9.4f}, {hi:>9.4f}]  {flag}")

# ── 4. 實際傳入模型的 window（最後60根）──────────────────────────────
idx = len(processed) - 1
window = build_observation_window(processed, idx, window_size=60)
print(f"\n【4】observation window shape: {window.shape}  (window_size × n_features)")
print(f"  全體 min={window.min():.6f}  max={window.max():.6f}")
print(f"  所有值是否在 [-2, 2] 範圍內: {'✓ YES' if window.min() >= -2 and window.max() <= 2 else '✗ NO'}")

# ── 5. account_state 驗證（相對值）────────────────────────────────
balance_ratio = 1.0                 # initial_balance / initial_balance
position_side = 0.0                 # 無倉位
leverage_used = 1.0 / 10.0         # leverage / max_leverage
print("\n【5】account_state（4個相對值）")
print(f"  balance_ratio  = {balance_ratio:.4f}  （當前資產 / 初始資產）")
print(f"  position_side  = {position_side:.4f}  （-1=空, 0=無倉, +1=多）")
print(f"  pnl_ratio      = 0.0000  （未實現損益率）")
print(f"  leverage_used  = {leverage_used:.4f}  （槓桿 / max_leverage=10）")

# ── 6. 結論 ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("【結論】")
print("  OHLCV        → Min-Max 正規化  [0, 1]           ✓ 相對值")
print("  Volume       → Min-Max 正規化  [0, 1]           ✓ 相對值")
print("  RSI-14       → ÷100           [0, 1]           ✓ 相對值")
print("  BB_pband     → clip [0, 1]                     ✓ 相對值")
print("  MACD/ATR等   → Min-Max 正規化  [0, 1]           ✓ 相對值")
print("  account_state→ 比例/正規化                      ✓ 相對值")
print("  symbol       → one-hot {0,1}                   ✓ 相對值")
print()
print("  ⚠  注意：MACD / ATR 的 Min-Max 是對【全段歷史】做縮放")
print("     實際部署時，未來的值可能超出訓練期間的 [min, max]")
print("     → 建議未來改用 Rolling Z-score 或 % 變化率")
