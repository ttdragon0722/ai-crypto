"""
trainer.py
----------
Main training loop. Reads train_config.yaml and orchestrates:
    Stage 1 → DecisionAgent training
    Stage 2 → PositionAgent training
Supports checkpoint resume and outputs runs/train/{run_id}/report.yaml.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

from data.dataset import MultiSymbolDataset
from envs.crypto_trading_env import CryptoTradingEnv, Stage
from models.decision_agent import DecisionAgent
from models.position_agent import PositionAgent
from models.networks import SymbolEmbedding
from train.sac import ReplayBuffer, Transition
from train.logger import make_logger


def _load_configs(
    train_cfg_path: str = "configs/train_config.yaml",
    env_cfg_path: str = "configs/env_config.yaml",
) -> tuple[dict, dict]:
    with open(train_cfg_path, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    with open(env_cfg_path, "r", encoding="utf-8") as f:
        env_cfg = yaml.safe_load(f)
    return train_cfg, env_cfg


def _build_run_id(cfg: dict) -> str:
    rid = cfg.get("run_id")
    if rid is None:
        rid = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    return rid


def _make_env(dataset: MultiSymbolDataset, env_cfg: dict, stage: Stage) -> CryptoTradingEnv:
    obs_cfg = env_cfg["observation"]
    emb_cfg = env_cfg["embedding"]
    rew_cfg = env_cfg["reward"]
    env_params = env_cfg["env"]

    return CryptoTradingEnv(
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
        stage=stage,
    )


def _obs_dim(env: CryptoTradingEnv) -> int:
    return int(np.prod(env.observation_space.shape))


def _train_one_stage(
    env: CryptoTradingEnv,
    agent: DecisionAgent | PositionAgent,
    replay_buffer: ReplayBuffer,
    run_dir: Path,
    logger,
    stage_name: str,
    n_episodes: int,
    steps_per_episode: int,
    batch_size: int,
    warmup_steps: int,
    eval_every: int,
    ckpt_every: int,
    dataset: MultiSymbolDataset,
    is_stage2: bool = False,
    stage1_agent: Optional[DecisionAgent] = None,
) -> list[float]:
    """Run training loop for one stage. Returns episode reward history."""
    from tqdm import tqdm

    global_step = 0
    reward_history: list[float] = []
    recent_losses: list[float] = []

    ep_bar = tqdm(
        range(1, n_episodes + 1),
        desc=f"[{stage_name}]",
        unit="ep",
        dynamic_ncols=True,
    )

    try:
        for ep in ep_bar:
            obs, info = env.reset()
            symbol = info["symbol"]
            sym_idx = dataset.symbol_index.encode(symbol)
            ep_reward = 0.0
            ep_critic_loss = 0.0
            ep_updates = 0

            for _ in range(steps_per_episode):
                # Stage 2: augment obs with Stage 1 output
                if is_stage2 and stage1_agent is not None:
                    s1_action = stage1_agent.get_deterministic_action(obs, sym_idx)
                    agent_obs = PositionAgent.augment_obs(obs, s1_action)
                    env._last_direction = float(s1_action[0])
                    env._last_confidence = float(s1_action[1])
                else:
                    agent_obs = obs

                # Warm-up: random actions
                if global_step < warmup_steps:
                    action = env.action_space.sample()
                else:
                    action = agent.select_action(agent_obs, sym_idx)

                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated
                next_sym_idx = dataset.symbol_index.encode(next_info["symbol"])

                replay_buffer.push(Transition(
                    obs=agent_obs,
                    symbol_idx=sym_idx,
                    action=action,
                    reward=reward,
                    next_obs=(
                        PositionAgent.augment_obs(next_obs, stage1_agent.get_deterministic_action(next_obs, next_sym_idx))
                        if is_stage2 and stage1_agent else next_obs
                    ),
                    next_symbol_idx=next_sym_idx,
                    done=done,
                ))

                obs = next_obs
                sym_idx = next_sym_idx
                ep_reward += reward
                global_step += 1

                # Training update
                if len(replay_buffer) >= batch_size and global_step >= warmup_steps:
                    metrics = agent.update(replay_buffer, batch_size)
                    metrics[f"{stage_name}/step_reward"] = reward
                    logger.log(metrics, step=global_step)
                    ep_critic_loss += metrics.get("critic_loss", 0.0)
                    ep_updates += 1

                if done:
                    break

            reward_history.append(ep_reward)
            if ep_updates > 0:
                recent_losses.append(ep_critic_loss / ep_updates)
            logger.log({f"{stage_name}/episode_reward": ep_reward}, step=ep)

            # 進度條後綴：symbol / reward / avg50 / critic_loss / buffer
            avg50 = float(np.mean(reward_history[-50:])) if len(reward_history) >= 2 else ep_reward
            avg_loss = float(np.mean(recent_losses[-20:])) if recent_losses else 0.0
            phase = "warmup" if global_step <= warmup_steps else "train"
            ep_bar.set_postfix({
                "sym":    symbol[:3],
                "r":      f"{ep_reward:+.3f}",
                "avg50":  f"{avg50:+.3f}",
                "loss":   f"{avg_loss:.4f}",
                "buf":    f"{len(replay_buffer):,}",
                "phase":  phase,
            })

            if ep % ckpt_every == 0:
                ckpt_path = run_dir / f"{stage_name}_ep{ep}.pth"
                agent.save(str(ckpt_path))
                ep_bar.write(f"  [ckpt] {ckpt_path.name} saved")

    except KeyboardInterrupt:
        ep_bar.write(f"\n  [interrupt] Ctrl+C detected — saving {stage_name}_interrupted.pth ...")
    finally:
        ep_bar.close()
        if reward_history:
            interrupted_path = run_dir / f"{stage_name}_interrupted.pth"
            agent.save(str(interrupted_path))
            print(f"  [ckpt] {interrupted_path.name} saved (ep={len(reward_history)})")
    return reward_history


def _configure_threads(num_workers: int) -> None:
    """Set PyTorch CPU thread counts for intra/inter-op parallelism."""
    torch.set_num_threads(num_workers)
    torch.set_num_interop_threads(max(1, num_workers // 2))
    print(f"[trainer] CPU threads  intra={num_workers}  inter={max(1, num_workers // 2)}")


def train(
    train_cfg_path: str = "configs/train_config.yaml",
    data_cfg_path: str = "configs/data_config.yaml",
    env_cfg_path: str = "configs/env_config.yaml",
    run_id: Optional[str] = None,
    stage1_episodes: Optional[int] = None,
    stage2_episodes: Optional[int] = None,
    resume_from: Optional[str] = None,
    num_workers: int = 8,
    stage2_only: bool = False,
    stage1_ckpt: Optional[str] = None,
) -> None:
    """Entry point for full two-stage training.

    Parameters
    ----------
    stage2_only : skip Stage 1 training entirely, use stage1_ckpt as the frozen model
    stage1_ckpt : path to a Stage 1 .pth file (required when stage2_only=True)
    """
    train_cfg, env_cfg = _load_configs(train_cfg_path, env_cfg_path)

    # CLI overrides take priority over yaml
    if run_id:
        train_cfg["run_id"] = run_id
    if stage1_episodes is not None:
        train_cfg["training"]["stage1_episodes"] = stage1_episodes
    if stage2_episodes is not None:
        train_cfg["training"]["stage2_episodes"] = stage2_episodes
    if resume_from is not None:
        train_cfg["training"]["resume_from"] = resume_from

    # Multi-core: set torch thread counts before any tensor ops
    _configure_threads(num_workers)

    run_id = _build_run_id(train_cfg)
    run_dir = Path(train_cfg["logging"]["log_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[trainer] run_id={run_id}  dir={run_dir}")

    # Dataset
    dataset = MultiSymbolDataset.from_config(data_cfg_path, split="train")

    # Config shortcuts
    sac_cfg = train_cfg["sac"]
    t_cfg = train_cfg["training"]
    emb_cfg = env_cfg["embedding"]
    obs_cfg = env_cfg["observation"]
    model_cfg = train_cfg.get("model", {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[trainer] device={device}")

    # Shared embedding (optional)
    shared_emb: Optional[SymbolEmbedding] = None
    if model_cfg.get("share_embedding", True):
        shared_emb = SymbolEmbedding(dataset.n_symbols, emb_cfg["dim"]).to(device)

    # Stage 1 env + agent
    env_s1 = _make_env(dataset, env_cfg, Stage.DECISION)
    obs_dim = _obs_dim(env_s1)

    sac_kwargs = {
        "lr_actor": sac_cfg["lr_actor"],
        "lr_critic": sac_cfg["lr_critic"],
        "lr_alpha": sac_cfg["lr_alpha"],
        "gamma": sac_cfg["gamma"],
        "tau": sac_cfg["tau"],
        "alpha_init": sac_cfg["alpha_init"],
        "auto_alpha": sac_cfg["auto_alpha"],
    }

    decision_agent = DecisionAgent(
        obs_dim=obs_dim,
        embed_dim=emb_cfg["dim"],
        n_symbols=dataset.n_symbols,
        hidden_dim=sac_cfg["hidden_dim"],
        sac_kwargs=sac_kwargs,
        shared_embedding=shared_emb,
        device=device,
    )

    log_cfg = {**train_cfg["logging"], "run_id": run_id}
    logger = make_logger(log_cfg)

    if stage2_only:
        # ── Stage 2 only mode: load frozen Stage 1 from checkpoint ──────
        ckpt_path = stage1_ckpt or t_cfg.get("resume_from")
        if not ckpt_path:
            raise ValueError(
                "--stage1-ckpt is required when using --stage2-only. "
                "Example: runs/train/test_run/stage1_ep100.pth"
            )
        decision_agent.load(str(ckpt_path))
        print(f"[trainer] Stage2-only mode: loaded Stage 1 from {ckpt_path}")
        # Copy the loaded checkpoint as stage1_final for this run
        decision_agent.save(str(run_dir / "stage1_final.pth"))
        s1_rewards = []
    else:
        # ── Full training: train Stage 1 first ──────────────────────────
        resume_path = t_cfg.get("resume_from")
        if resume_path:
            ckpt = next(Path(resume_path).glob("stage1_*.pth"), None)
            if ckpt:
                decision_agent.load(str(ckpt))
                print(f"[trainer] Resumed Stage 1 from {ckpt}")

        rb_s1 = ReplayBuffer(sac_cfg["replay_buffer_size"], obs_dim, DecisionAgent.ACTION_DIM)

        print("\n[trainer] ===== Stage 1: Decision Agent =====")
        s1_rewards = _train_one_stage(
            env=env_s1,
            agent=decision_agent,
            replay_buffer=rb_s1,
            run_dir=run_dir,
            logger=logger,
            stage_name="stage1",
            n_episodes=t_cfg["stage1_episodes"],
            steps_per_episode=t_cfg["steps_per_episode"],
            batch_size=sac_cfg["batch_size"],
            warmup_steps=sac_cfg["warmup_steps"],
            eval_every=t_cfg["eval_every"],
            ckpt_every=t_cfg["checkpoint_every"],
            dataset=dataset,
            is_stage2=False,
        )
        decision_agent.save(str(run_dir / "stage1_final.pth"))

    # Stage 2 env + agent
    env_s2 = _make_env(dataset, env_cfg, Stage.POSITION)
    obs_dim_s2 = _obs_dim(env_s2)  # same as obs_dim

    position_agent = PositionAgent(
        obs_dim=obs_dim_s2,
        stage1_dim=DecisionAgent.ACTION_DIM,
        embed_dim=emb_cfg["dim"],
        n_symbols=dataset.n_symbols,
        hidden_dim=sac_cfg["hidden_dim"],
        sac_kwargs=sac_kwargs,
        shared_embedding=shared_emb,
        device=device,
    )

    rb_s2 = ReplayBuffer(
        sac_cfg["replay_buffer_size"],
        obs_dim_s2 + DecisionAgent.ACTION_DIM,
        PositionAgent.ACTION_DIM,
    )

    print("\n[trainer] ===== Stage 2: Position Agent =====")
    s2_rewards = _train_one_stage(
        env=env_s2,
        agent=position_agent,
        replay_buffer=rb_s2,
        run_dir=run_dir,
        logger=logger,
        stage_name="stage2",
        n_episodes=t_cfg["stage2_episodes"],
        steps_per_episode=t_cfg["steps_per_episode"],
        batch_size=sac_cfg["batch_size"],
        warmup_steps=sac_cfg["warmup_steps"],
        eval_every=t_cfg["eval_every"],
        ckpt_every=t_cfg["checkpoint_every"],
        dataset=dataset,
        is_stage2=True,
        stage1_agent=decision_agent,
    )
    position_agent.save(str(run_dir / "stage2_final.pth"))

    # Write report
    report = {
        "run_id": run_id,
        "stage1": {
            "episodes": t_cfg["stage1_episodes"],
            "final_reward": float(s1_rewards[-1]) if s1_rewards else 0,
            "avg_last50": float(np.mean(s1_rewards[-50:])) if s1_rewards else 0,
        },
        "stage2": {
            "episodes": t_cfg["stage2_episodes"],
            "final_reward": float(s2_rewards[-1]) if s2_rewards else 0,
            "avg_last50": float(np.mean(s2_rewards[-50:])) if s2_rewards else 0,
        },
        "hyperparams": sac_cfg,
    }
    report_path = run_dir / "report.yaml"
    with open(report_path, "w", encoding="utf-8") as f:
        yaml.dump(report, f, default_flow_style=False, allow_unicode=True)
    print(f"\n[trainer] Report saved → {report_path}")

    logger.close()


if __name__ == "__main__":
    train()
