"""快速驗證 obs_space 與實際 obs 形狀是否一致"""
import yaml
import numpy as np
from data.dataset import MultiSymbolDataset
from envs.crypto_trading_env import CryptoTradingEnv, Stage

with open("configs/env_config.yaml") as f:
    env_cfg = yaml.safe_load(f)

dataset = MultiSymbolDataset.from_config("configs/data_config.yaml", split="train")
obs_cfg = env_cfg["observation"]
emb_cfg = env_cfg["embedding"]
rew_cfg = env_cfg["reward"]
ep = env_cfg["env"]

env = CryptoTradingEnv(
    dataset=dataset,
    window_size=obs_cfg["window_size"],
    embedding_dim=emb_cfg["dim"],
    account_state_dim=obs_cfg["account_state_dim"],
    initial_balance=ep["initial_balance"],
    trading_fee=ep["trading_fee"],
    direction_threshold=ep["direction_threshold"],
    reward_cfg={k: rew_cfg[k] for k in ("alpha","beta","gamma","mdd_threshold","sharpe_window")},
    stage=Stage.DECISION,
)
obs, _ = env.reset()
declared = env.observation_space.shape[0]
actual   = obs.shape[0]
n_f      = env._n_features
w        = obs_cfg["window_size"]
n_sym    = dataset.n_symbols
acc      = obs_cfg["account_state_dim"]

print(f"obs_space (declared): {declared}")
print(f"actual obs shape    : {actual}")
print(f"breakdown           : {w} x {n_f} (window) + {n_sym} (onehot) + {acc} (account) = {w*n_f+n_sym+acc}")
print(f"MATCH               : {'✓ OK' if declared == actual else '✗ MISMATCH'}")
