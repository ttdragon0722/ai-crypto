"""
detect.py
---------
Real-time inference module.
Fetches latest N candles → runs Stage 1 → Stage 2 → outputs structured YAML/JSON signal.
execute_order() interface is reserved (not implemented).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml


def detect(
    symbol: str,
    run_id: str,
    train_cfg_path: str = "configs/train_config.yaml",
    data_cfg_path: str = "configs/data_config.yaml",
    env_cfg_path: str = "configs/env_config.yaml",
    output_format: str = "yaml",
    output_path: Optional[str] = None,
) -> dict:
    """
    Fetch latest candles for `symbol`, run inference, and return a structured signal.

    Parameters
    ----------
    symbol        : e.g. "BTCUSDT"
    run_id        : training run directory under runs/train/
    output_format : "yaml" or "json"
    output_path   : if provided, writes signal to this path

    Returns
    -------
    dict matching the signal schema (see YAML example in module docstring)
    """
    with open(train_cfg_path, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    with open(data_cfg_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(env_cfg_path, "r", encoding="utf-8") as f:
        env_cfg = yaml.safe_load(f)

    # ------------------------------------------------------------------
    # Fetch latest candles
    # ------------------------------------------------------------------
    from data.fetch_bybit_data import _exchange_factory, fetch_ohlcv
    import pandas as pd

    exchange = _exchange_factory(data_cfg["exchange"])
    exchange.load_markets()

    timeframe = data_cfg["timeframe"]
    window_size = env_cfg["observation"]["window_size"]
    n_candles = window_size + 50  # extra buffer

    ccxt_symbol = f"{symbol[:-4]}/{symbol[-4:]}" if symbol.endswith("USDT") else symbol
    since_ms = int(
        (pd.Timestamp.utcnow() - pd.Timedelta(minutes=_timeframe_minutes(timeframe) * n_candles))
        .timestamp() * 1000
    )
    raw_df = fetch_ohlcv(exchange, ccxt_symbol, timeframe, since_ms, until_ms=None, limit=n_candles)

    if len(raw_df) < window_size:
        raise ValueError(f"Not enough candles for {symbol}: got {len(raw_df)}, need {window_size}")

    # ------------------------------------------------------------------
    # Preprocess
    # ------------------------------------------------------------------
    from data.preprocessor import SymbolIndex, preprocess, build_observation_window

    all_symbols = data_cfg["symbols"]
    symbol_index = SymbolIndex(all_symbols)
    processed_df, _ = preprocess(raw_df, symbol, symbol_index, drop_na=True)
    sym_idx = symbol_index.encode(symbol)

    # Build observation from the latest window
    idx = len(processed_df) - 1
    window = build_observation_window(processed_df, idx, window_size)
    account_state = np.zeros(env_cfg["observation"]["account_state_dim"], dtype=np.float32)
    symbol_vec = symbol_index.one_hot(symbol)

    obs = np.concatenate([window.flatten(), symbol_vec, account_state]).astype(np.float32)

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    from models.decision_agent import DecisionAgent
    from models.position_agent import PositionAgent
    from models.networks import SymbolEmbedding

    log_dir = train_cfg["logging"]["log_dir"]
    run_dir = Path(log_dir) / run_id
    emb_cfg = env_cfg["embedding"]
    sac_cfg = train_cfg["sac"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    shared_emb: Optional[SymbolEmbedding] = None
    if train_cfg.get("model", {}).get("share_embedding", True):
        shared_emb = SymbolEmbedding(len(all_symbols), emb_cfg["dim"]).to(device)

    obs_dim = len(obs)

    decision_agent = DecisionAgent(
        obs_dim=obs_dim,
        embed_dim=emb_cfg["dim"],
        n_symbols=len(all_symbols),
        hidden_dim=sac_cfg["hidden_dim"],
        shared_embedding=shared_emb,
        device=device,
    )
    decision_agent.load(str(run_dir / "stage1_final.pth"))

    position_agent = PositionAgent(
        obs_dim=obs_dim,
        stage1_dim=DecisionAgent.ACTION_DIM,
        embed_dim=emb_cfg["dim"],
        n_symbols=len(all_symbols),
        hidden_dim=sac_cfg["hidden_dim"],
        shared_embedding=shared_emb,
        device=device,
    )
    position_agent.load(str(run_dir / "stage2_final.pth"))

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    direction_threshold = env_cfg["env"]["direction_threshold"]

    s1_action = decision_agent.get_deterministic_action(obs, sym_idx)
    s1_result = DecisionAgent.interpret(s1_action, direction_threshold)

    aug_obs = PositionAgent.augment_obs(obs, s1_action)
    s2_action = position_agent.get_deterministic_action(aug_obs, sym_idx)
    s2_result = PositionAgent.interpret(s2_action)

    signal = {
        "symbol": symbol,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": s1_result["decision"],
        "confidence": round(float(s1_result["confidence"]), 4),
        "position_size": round(s2_result["position_size"], 4),
        "leverage": round(s2_result["leverage"], 2),
        "take_profit": round(s2_result["take_profit"], 4),
        "stop_loss": round(s2_result["stop_loss"], 4),
    }

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            if output_format == "json":
                json.dump(signal, f, indent=2, ensure_ascii=False)
            else:
                yaml.dump(signal, f, default_flow_style=False, allow_unicode=True)
        print(f"[detect] Signal written → {output_path}")

    return signal


def execute_order(signal: dict) -> None:
    """
    Reserved interface for live order execution via Bybit API.
    Not implemented in Phase 1.

    Parameters
    ----------
    signal : structured signal dict from detect()
    """
    raise NotImplementedError(
        "execute_order() is reserved for Phase 2 live trading implementation. "
        "Signal schema: symbol, decision, confidence, position_size, leverage, take_profit, stop_loss"
    )


def _timeframe_minutes(timeframe: str) -> int:
    """Convert ccxt timeframe string to minutes."""
    mapping = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
    return mapping.get(timeframe, 5)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run real-time inference for a symbol")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--format", type=str, default="yaml", choices=["yaml", "json"])
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    result = detect(
        symbol=args.symbol,
        run_id=args.run_id,
        output_format=args.format,
        output_path=args.output,
    )
    print(yaml.dump(result, default_flow_style=False))
