"""
preprocessor.py
---------------
Technical indicator calculation, normalization, and symbol embedding generation.
All operations are vectorized via NumPy / Pandas — no Python for-loops over candles.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import ta


# ---------------------------------------------------------------------------
# Technical Indicators
# ---------------------------------------------------------------------------

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RSI, MACD, Bollinger Bands, and ATR and append as new columns.

    Input columns expected: [open, high, low, close, volume]
    Returns new DataFrame with added indicator columns (no in-place mutation).
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]

    indicators: dict[str, pd.Series] = {}

    # RSI (14)
    indicators["rsi_14"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # MACD
    macd_obj = ta.trend.MACD(close)
    indicators["macd"] = macd_obj.macd()
    indicators["macd_signal"] = macd_obj.macd_signal()
    indicators["macd_diff"] = macd_obj.macd_diff()

    # Bollinger Bands (20, 2σ)
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    indicators["bb_upper"] = bb.bollinger_hband()
    indicators["bb_mid"] = bb.bollinger_mavg()
    indicators["bb_lower"] = bb.bollinger_lband()
    indicators["bb_pband"] = bb.bollinger_pband()   # position within bands [0,1]
    indicators["bb_wband"] = bb.bollinger_wband()   # bandwidth

    # ATR (14)
    indicators["atr_14"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    indicator_df = pd.DataFrame(indicators, index=df.index)
    return pd.concat([df, indicator_df], axis=1)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def _minmax_scale(series: pd.Series, eps: float = 1e-8) -> pd.Series:
    """Min-Max scale to [0, 1]; returns new Series."""
    lo, hi = series.min(), series.max()
    return (series - lo) / (hi - lo + eps)


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize price/volume columns using Min-Max scaling.
    Indicator columns that are already bounded (e.g. rsi, bb_pband) are kept as-is.
    Returns a new DataFrame.
    """
    price_cols = ["open", "high", "low", "close"]
    volume_cols = ["volume"]
    indicator_cols_to_scale = [
        "macd", "macd_signal", "macd_diff",
        "bb_upper", "bb_mid", "bb_lower", "bb_wband", "atr_14",
    ]
    # Already [0,1]: rsi_14 (scaled ÷100), bb_pband
    already_bounded = {
        "rsi_14": lambda s: s / 100.0,
        "bb_pband": lambda s: s.clip(0, 1),
    }

    scaled: dict[str, pd.Series] = {}

    for col in price_cols + volume_cols + indicator_cols_to_scale:
        if col in df.columns:
            scaled[col] = _minmax_scale(df[col])

    for col, fn in already_bounded.items():
        if col in df.columns:
            scaled[col] = fn(df[col])

    result = df.copy()
    for col, series in scaled.items():
        result = result.assign(**{col: series})

    return result


# ---------------------------------------------------------------------------
# Symbol Embedding
# ---------------------------------------------------------------------------

class SymbolIndex:
    """
    Maps symbol strings to integer indices for embedding lookup.
    Immutable after construction.
    """

    def __init__(self, symbols: list[str]) -> None:
        self._sym2idx: dict[str, int] = {s: i for i, s in enumerate(sorted(symbols))}
        self._idx2sym: dict[int, str] = {i: s for s, i in self._sym2idx.items()}

    @property
    def n_symbols(self) -> int:
        return len(self._sym2idx)

    def encode(self, symbol: str) -> int:
        if symbol not in self._sym2idx:
            raise KeyError(f"Unknown symbol '{symbol}'. Known: {list(self._sym2idx)}")
        return self._sym2idx[symbol]

    def decode(self, idx: int) -> str:
        return self._idx2sym[idx]

    def one_hot(self, symbol: str) -> np.ndarray:
        """Return one-hot vector of shape (n_symbols,)."""
        vec = np.zeros(self.n_symbols, dtype=np.float32)
        vec[self.encode(symbol)] = 1.0
        return vec


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    symbol: str,
    symbol_index: SymbolIndex,
    drop_na: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Run the full preprocessing pipeline on one symbol's OHLCV DataFrame.

    Returns
    -------
    processed_df : pd.DataFrame
        OHLCV + normalized technical indicators (NaN rows dropped if drop_na=True)
    symbol_vec : np.ndarray of shape (n_symbols,) or (embed_dim,)
        One-hot encoding by default; replaced by learned embedding at runtime.
    """
    with_indicators = add_technical_indicators(df)
    normalized = normalize_ohlcv(with_indicators)

    if drop_na:
        normalized = normalized.dropna()

    symbol_vec = symbol_index.one_hot(symbol)
    return normalized, symbol_vec


def build_observation_window(
    df: pd.DataFrame,
    idx: int,
    window_size: int,
    feature_cols: Optional[list[str]] = None,
) -> np.ndarray:
    """
    Extract a sliding window of shape (window_size, n_features) ending at idx (inclusive).

    Parameters
    ----------
    df          : normalized DataFrame
    idx         : current row index (integer position)
    window_size : lookback length
    feature_cols: columns to include; None = all columns

    Returns
    -------
    np.ndarray of shape (window_size, n_features), dtype float32
    """
    cols = feature_cols if feature_cols is not None else df.columns.tolist()
    start = max(0, idx - window_size + 1)
    window = df.iloc[start : idx + 1][cols].values.astype(np.float32)

    # Pad with zeros at the front if not enough history
    if window.shape[0] < window_size:
        pad = np.zeros((window_size - window.shape[0], window.shape[1]), dtype=np.float32)
        window = np.concatenate([pad, window], axis=0)

    return window
