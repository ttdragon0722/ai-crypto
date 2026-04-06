"""
dataset.py
----------
MultiSymbolDataset — unified data interface for multi-symbol OHLCV.
Supports random symbol sampling during training for cross-symbol generalization.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from data.fetch_bybit_data import load_cached
from data.preprocessor import (
    SymbolIndex,
    preprocess,
    build_observation_window,
)


class MultiSymbolDataset:
    """
    Loads and manages preprocessed OHLCV data for multiple symbols.

    Usage
    -----
    dataset = MultiSymbolDataset.from_config("configs/data_config.yaml")
    obs, sym_vec, price = dataset.sample_window(window_size=60)

    Parameters
    ----------
    symbol_data   : dict[str, pd.DataFrame] — symbol → preprocessed DataFrame
    symbol_index  : SymbolIndex — symbol ↔ int mapping
    feature_cols  : list of column names to include in observation window
    split         : "train" / "val" / "test"
    train_ratio   : fraction of data used for training
    val_ratio     : fraction used for validation
    """

    def __init__(
        self,
        symbol_data: dict[str, pd.DataFrame],
        symbol_index: SymbolIndex,
        feature_cols: Optional[list[str]] = None,
        split: str = "train",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
    ) -> None:
        self._symbol_index = symbol_index
        self._split = split
        self._feature_cols = feature_cols

        # Apply time-based split per symbol
        self._data: dict[str, pd.DataFrame] = {}
        for sym, df in symbol_data.items():
            n = len(df)
            train_end = int(n * train_ratio)
            val_end = int(n * (train_ratio + val_ratio))

            if split == "train":
                self._data[sym] = df.iloc[:train_end].reset_index(drop=True)
            elif split == "val":
                self._data[sym] = df.iloc[train_end:val_end].reset_index(drop=True)
            elif split == "test":
                self._data[sym] = df.iloc[val_end:].reset_index(drop=True)
            else:
                raise ValueError(f"split must be 'train'/'val'/'test', got '{split}'")

        self._symbols: list[str] = list(self._data.keys())

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/data_config.yaml",
        split: str = "train",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
    ) -> "MultiSymbolDataset":
        """Load all symbols defined in data_config.yaml from disk cache."""
        import yaml

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        symbols: list[str] = config["symbols"]
        timeframe: str = config["timeframe"]
        cache_dir: str = config["storage"]["dir"]
        fmt: str = config["storage"]["format"]

        symbol_index = SymbolIndex(symbols)
        symbol_data: dict[str, pd.DataFrame] = {}

        for sym in symbols:
            raw_df = load_cached(sym, timeframe, cache_dir=cache_dir, fmt=fmt)
            processed_df, _ = preprocess(raw_df, sym, symbol_index, drop_na=True)
            symbol_data[sym] = processed_df
            print(f"[dataset] loaded {sym}: {len(processed_df)} rows ({split})")

        return cls(
            symbol_data=symbol_data,
            symbol_index=symbol_index,
            split=split,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def symbols(self) -> list[str]:
        return self._symbols

    @property
    def symbol_index(self) -> SymbolIndex:
        return self._symbol_index

    @property
    def n_symbols(self) -> int:
        return self._symbol_index.n_symbols

    def n_rows(self, symbol: str) -> int:
        return len(self._data[symbol])

    def get_df(self, symbol: str) -> pd.DataFrame:
        """Return the preprocessed DataFrame for a specific symbol."""
        return self._data[symbol]

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample_symbol(self, rng: Optional[np.random.Generator] = None) -> str:
        """Randomly sample one symbol (uniform)."""
        rng = rng or np.random.default_rng()
        return rng.choice(self._symbols)

    def get_window(
        self,
        symbol: str,
        idx: int,
        window_size: int,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Get observation window ending at idx for the given symbol.

        Returns
        -------
        window     : np.ndarray (window_size, n_features) — normalized OHLCV + indicators
        symbol_vec : np.ndarray (n_symbols,) — one-hot symbol encoding
        close_price: float — raw (unnormalized) close price at idx for PnL calculation
        """
        df = self._data[symbol]
        feature_cols = self._feature_cols or df.columns.tolist()
        window = build_observation_window(df, idx, window_size, feature_cols)
        symbol_vec = self._symbol_index.one_hot(symbol)
        close_price = float(df["close"].iloc[idx])
        return window, symbol_vec, close_price

    def sample_window(
        self,
        window_size: int,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[str, int, np.ndarray, np.ndarray, float]:
        """
        Randomly sample a (symbol, idx) pair and return its observation window.

        Returns
        -------
        symbol      : str
        idx         : int — sampled row index
        window      : np.ndarray (window_size, n_features)
        symbol_vec  : np.ndarray (n_symbols,)
        close_price : float
        """
        rng = rng or np.random.default_rng()
        symbol = self.sample_symbol(rng)
        df = self._data[symbol]
        idx = int(rng.integers(window_size, len(df)))
        window, symbol_vec, close_price = self.get_window(symbol, idx, window_size)
        return symbol, idx, window, symbol_vec, close_price

    # ------------------------------------------------------------------
    # Reserved: external indicator interface
    # ------------------------------------------------------------------

    def get_external_indicators(self, symbol: str, idx: int) -> np.ndarray:
        """
        Reserved interface for external signal inputs (e.g. fear & greed, on-chain).
        Not implemented in Phase 1 — returns empty array.

        Returns
        -------
        np.ndarray of shape (0,)
        """
        return np.empty(0, dtype=np.float32)
