"""
analyzer.py
-----------
Validation analysis module.
Loads trained models → runs inference on validation set →
outputs Cumulative Returns, Drawdown, Sharpe/Sortino charts via vectorbt.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import yaml


def run_analysis(
    run_id: str,
    data_cfg_path: str = "configs/data_config.yaml",
    env_cfg_path: str = "configs/env_config.yaml",
    train_cfg_path: str = "configs/train_config.yaml",
    output_dir: Optional[str] = None,
    split: str = "val",
    symbol: Optional[str] = None,
) -> dict:
    """
    Load Stage 1 + Stage 2 models for a given run_id, run inference on the
    validation split, and output performance charts.

    Parameters
    ----------
    run_id      : training run identifier (must have stage1_final.pth + stage2_final.pth)
    output_dir  : directory for chart output (default: runs/analyze/{run_id})

    Returns
    -------
    dict with keys: sharpe, sortino, max_drawdown, total_return, n_trades
    """
    with open(train_cfg_path, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    with open(env_cfg_path, "r", encoding="utf-8") as f:
        env_cfg = yaml.safe_load(f)

    log_dir = train_cfg["logging"]["log_dir"]
    run_dir = Path(log_dir) / run_id
    out_dir = Path(output_dir) if output_dir else Path("runs/analyze") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    from data.dataset import MultiSymbolDataset
    from models.decision_agent import DecisionAgent
    from models.position_agent import PositionAgent
    from models.networks import SymbolEmbedding
    from envs.crypto_trading_env import CryptoTradingEnv, Stage

    dataset = MultiSymbolDataset.from_config(data_cfg_path, split=split)

    emb_cfg = env_cfg["embedding"]
    obs_cfg = env_cfg["observation"]
    env_params = env_cfg["env"]
    rew_cfg = env_cfg["reward"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    shared_emb: Optional[SymbolEmbedding] = None
    if train_cfg.get("model", {}).get("share_embedding", True):
        shared_emb = SymbolEmbedding(dataset.n_symbols, emb_cfg["dim"]).to(device)

    # Build environment to get obs_dim
    env = CryptoTradingEnv(
        dataset=dataset,
        window_size=obs_cfg["window_size"],
        embedding_dim=emb_cfg["dim"],
        account_state_dim=obs_cfg["account_state_dim"],
        initial_balance=env_params["initial_balance"],
        trading_fee=env_params["trading_fee"],
        direction_threshold=env_params["direction_threshold"],
        reward_cfg={
            "alpha": rew_cfg["alpha"],
            "beta": rew_cfg["beta"],
            "gamma": rew_cfg["gamma"],
            "mdd_threshold": rew_cfg["mdd_threshold"],
            "sharpe_window": rew_cfg["sharpe_window"],
        },
        stage=Stage.DECISION,
    )
    obs_dim = int(np.prod(env.observation_space.shape))

    sac_cfg = train_cfg["sac"]
    decision_agent = DecisionAgent(
        obs_dim=obs_dim,
        embed_dim=emb_cfg["dim"],
        n_symbols=dataset.n_symbols,
        hidden_dim=sac_cfg["hidden_dim"],
        shared_embedding=shared_emb,
        device=device,
    )
    decision_agent.load(str(run_dir / "stage1_final.pth"))

    position_agent = PositionAgent(
        obs_dim=obs_dim,
        stage1_dim=DecisionAgent.ACTION_DIM,
        embed_dim=emb_cfg["dim"],
        n_symbols=dataset.n_symbols,
        hidden_dim=sac_cfg["hidden_dim"],
        shared_embedding=shared_emb,
        device=device,
    )
    position_agent.load(str(run_dir / "stage2_final.pth"))

    # ------------------------------------------------------------------
    # Inference on validation set
    # ------------------------------------------------------------------
    portfolio_values: list[float] = [env_params["initial_balance"]]
    balance = env_params["initial_balance"]

    # Use specified symbol or let env sample randomly
    reset_options = {"symbol": symbol} if symbol else None
    obs, info = env.reset(seed=42, options=reset_options)
    symbol = info["symbol"]
    sym_idx = dataset.symbol_index.encode(symbol)

    n_steps = len(dataset.get_df(symbol)) - obs_cfg["window_size"] - 1
    trade_log: list[dict] = []

    env.set_stage(Stage.DECISION)
    for step in range(n_steps):
        # Stage 1
        s1_action = decision_agent.get_deterministic_action(obs, sym_idx)
        s1_info = DecisionAgent.interpret(s1_action, env_params["direction_threshold"])

        # Stage 2
        env.set_stage(Stage.POSITION)
        env._last_direction = float(s1_action[0])
        env._last_confidence = float(s1_action[1])
        aug_obs = PositionAgent.augment_obs(obs, s1_action)
        s2_action = position_agent.get_deterministic_action(aug_obs, sym_idx)
        s2_info = PositionAgent.interpret(s2_action)

        # Step the position env
        obs, reward, terminated, truncated, step_info = env.step_stage2(s2_action)
        balance = step_info.get("balance", balance)
        portfolio_values.append(balance)

        trade_log.append({
            "step": step,
            "decision": s1_info["decision"],
            "confidence": s1_info["confidence"],
            **s2_info,
            "step_return": step_info.get("step_return", 0.0),
            "balance": balance,
        })

        env.set_stage(Stage.DECISION)
        if terminated or truncated:
            break

    # ------------------------------------------------------------------
    # Metrics + charts via vectorbt
    # ------------------------------------------------------------------
    returns_arr = np.diff(portfolio_values) / (np.array(portfolio_values[:-1]) + 1e-8)
    stats = _compute_metrics(portfolio_values, returns_arr)

    try:
        _plot_charts(portfolio_values, returns_arr, out_dir)
        print(f"[analyzer] Charts saved → {out_dir}")
    except ImportError:
        print("[analyzer] vectorbt/matplotlib not available — skipping charts")

    # Save trade log
    pd.DataFrame(trade_log).to_csv(out_dir / "trade_log.csv", index=False)
    print(f"[analyzer] Trade log → {out_dir / 'trade_log.csv'}")
    print(f"[analyzer] Metrics: {stats}")
    return stats


def _compute_metrics(portfolio_values: list[float], returns: np.ndarray) -> dict:
    """Compute Sharpe, Sortino, Max Drawdown, total return."""
    eps = 1e-8
    mean_r = returns.mean()
    std_r = returns.std() + eps
    downside = returns[returns < 0]
    sortino_denom = (downside.std() + eps) if len(downside) > 0 else eps

    sharpe = float(mean_r / std_r * np.sqrt(len(returns)))
    sortino = float(mean_r / sortino_denom * np.sqrt(len(returns)))

    cum_max = np.maximum.accumulate(portfolio_values)
    drawdowns = (cum_max - np.array(portfolio_values)) / (cum_max + eps)
    max_drawdown = float(drawdowns.max())

    total_return = (portfolio_values[-1] - portfolio_values[0]) / (portfolio_values[0] + eps)

    return {
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "total_return": total_return,
        "n_steps": len(portfolio_values) - 1,
    }


def _plot_charts(
    portfolio_values: list[float],
    returns: np.ndarray,
    out_dir: Path,
) -> None:
    """Generate Cumulative Return and Drawdown charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pv = np.array(portfolio_values)
    cum_returns = pv / pv[0] - 1.0
    cum_max = np.maximum.accumulate(pv)
    drawdowns = (cum_max - pv) / (cum_max + 1e-8)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(cum_returns * 100, color="steelblue", linewidth=1.5)
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Cumulative Return (%)")
    axes[0].set_title("Portfolio Performance")
    axes[0].grid(alpha=0.3)

    axes[1].fill_between(range(len(drawdowns)), -drawdowns * 100, 0, color="crimson", alpha=0.4)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Step")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / "performance.png", dpi=150)
    plt.close(fig)
