# Crypto DRL Trading System — CLAUDE.md

## 專案概述

基於 **SAC（Soft Actor-Critic）** 深度強化學習的加密貨幣短中線自動交易系統。
交易所：Bybit（透過 `ccxt` 串接，僅公開 OHLCV，不需 API Key）。

---

## 檔案結構

```
ai-crypto/
├── configs/
│   ├── data_config.yaml      # 幣種清單、時間範圍、資料來源
│   ├── env_config.yaml       # Observation window、reward 係數、action space
│   └── train_config.yaml     # SAC 超參數、訓練集數、log backend
│
├── data/
│   ├── fetch_bybit_data.py   # ccxt 抓取 Bybit OHLCV，含分頁 + 本地快取邏輯
│   ├── preprocessor.py       # RSI/MACD/BB/ATR 計算、Min-Max 正規化、SymbolIndex
│   ├── dataset.py            # MultiSymbolDataset — train/val/test split + 滑動視窗
│   └── cache/                # 已下載的 .parquet 快取（不進 git）
│       ├── BTCUSDT_15m.parquet
│       ├── ETHUSDT_15m.parquet
│       ├── BNBUSDT_15m.parquet
│       ├── SOLUSDT_15m.parquet
│       └── XRPUSDT_15m.parquet
│
├── envs/
│   ├── crypto_trading_env.py # gymnasium.Env，Stage 1 / Stage 2 分離介面
│   ├── reward.py             # Sharpe Ratio 滾動計算 + MDD 懲罰
│   └── spaces.py             # Observation / Action space 定義工廠
│
├── models/
│   ├── networks.py           # SymbolEmbedding、GaussianActor、TwinCritic
│   ├── decision_agent.py     # Stage 1 SAC Agent（方向 + 信心）
│   ├── position_agent.py     # Stage 2 SAC Agent（倉位 + 槓桿 + TP/SL）
│   └── saved/                # .pth 模型權重存放
│
├── train/
│   ├── sac.py                # SAC 核心：ReplayBuffer + SACAgent
│   ├── trainer.py            # 主訓練流程（Stage 1 → Stage 2）
│   └── logger.py             # TensorBoard / WandB 抽象介面
│
├── valid/
│   └── analyzer.py           # 載入模型 → 驗證集推理 → 圖表輸出
│
├── detect/
│   └── detect.py             # 即時推理，輸出 YAML/JSON 訊號
│
├── runs/
│   ├── train/{run_id}/       # TensorBoard log、checkpoints、report.yaml
│   └── analyze/{run_id}/     # performance.png、trade_log.csv
│
├── tools/
│   └── read_parquet.py       # 讀取並印出 .parquet 內容的工具
│
├── scripts/
│   └── download_data.py      # 舊版 CLI 下載工具（已整合進 main.py）
│
├── main.py                   # 統一 CLI 入口
├── requirements.txt
└── environment.yml           # conda 環境（name: ai-stock）
```

---

## CLI 指令總覽

```

```

```bash
# 下載資料（支援快取，第二次執行只補抓缺口）
python main.py download
python main.py download --symbols BTCUSDT ETHUSDT --start 2020-01-01 --end 2025-01-01
python main.py download --timeframe 1h
python main.py download --force          # 強制重新下載覆蓋快取

# 訓練
python main.py train
python main.py train --run-id my_run --stage1-episodes 300 --stage2-episodes 300
python main.py train --resume-from runs/train/20260406_123456_abc123

# 驗證分析
python main.py analyze --run-id <run_id>
python main.py analyze --run-id <run_id> --split test --symbol BTCUSDT

# 即時推理
python main.py detect --symbol BTCUSDT --run-id <run_id>
python main.py detect --symbol ETHUSDT --run-id <run_id> --format json --output signal.json

# 環境健康檢查
python main.py check-env

# 工具
python tools/read_parquet.py data/cache/BTCUSDT_15m.parquet
python tools/read_parquet.py data/cache/BTCUSDT_15m.parquet --rows 20 --tail
```

---

## 資料下載流程

```
python main.py download
         │
         ▼
fetch_bybit_data.py::fetch_all_symbols()
         │
         ├─ 讀取 configs/data_config.yaml
         │    symbols: [BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT]
         │    timeframe: 15m
         │    history.start: 2020-01-01
         │
         ├─ 對每個幣種：
         │    ┌─ cache 已存在且覆蓋請求區間？
         │    │    YES → 直接讀取，跳過下載（✓ skipped）
         │    │    NO（快取尾端不足）→ 只補抓缺口，append 合併
         │    │    NO（不存在 / --force）→ 全量下載
         │    │
         │    └─ fetch_ohlcv()：timestamp 驅動分頁
         │         while current_since < effective_until:
         │             fetch 1000 根 → current_since = last_ts + step_ms
         │         （每批間隔 ≥0.2s，共約 175 次/幣種）
         │
         └─ 儲存至 data/cache/{SYMBOL}_{timeframe}.parquet
```

**快取規則：**
- 快取完全覆蓋 → 跳過
- 快取有缺口（尾端不足）→ 補抓後 append
- `--force` → 強制全量重下載

---

## 訓練流程（`python main.py train`）

### 整體架構

```
train/trainer.py::train()
    │
    ├─ 讀取 configs/train_config.yaml + env_config.yaml
    ├─ MultiSymbolDataset.from_config()   → 載入快取，切 train(80%) split
    ├─ 建立 SymbolEmbedding（可兩 Agent 共享）
    │
    ├─── STAGE 1 訓練 ──────────────────────────────────────────
    │   env = CryptoTradingEnv(stage=DECISION)
    │   agent = DecisionAgent（SAC，action_dim=2）
    │   ReplayBuffer(capacity=1,000,000)
    │
    │   for ep in range(stage1_episodes=500):
    │       env.reset()  → 隨機選幣種、隨機起始 idx
    │       for step in range(steps_per_episode=1000):
    │           warmup_steps=1000 內：random action
    │           之後：agent.select_action(obs, sym_idx)
    │           env.step_stage1(action)
    │               → reward = direction × confidence × |actual_return|
    │           replay_buffer.push(Transition)
    │           agent.update(batch=256) → SAC gradient step
    │       每 50 ep 印 eval，每 100 ep 存 checkpoint
    │   → 存 stage1_final.pth
    │
    ├─── STAGE 2 訓練 ──────────────────────────────────────────
    │   env = CryptoTradingEnv(stage=POSITION)
    │   agent = PositionAgent（SAC，action_dim=4）
    │   obs = base_obs + stage1_action（augment_obs）
    │
    │   for ep in range(stage2_episodes=500):
    │       for step:
    │           s1_action = decision_agent.get_deterministic_action(obs)
    │           aug_obs = [obs | direction, confidence]
    │           action = position_agent.select_action(aug_obs)
    │           env.step_stage2(action)
    │               → 執行槓桿交易，TP/SL 截斷
    │               → reward = α·SharpeIncrement - β·MDD - γ·TxCost
    │           replay_buffer.push(Transition)
    │           agent.update(batch=256)
    │   → 存 stage2_final.pth
    │
    └─ 輸出 runs/train/{run_id}/report.yaml
```

### SAC 更新（每 step 一次）

```
ReplayBuffer.sample(batch=256)
    │
    ├─ Critic update
    │   next_action, log_pi = actor(next_obs)
    │   q_target = reward + γ × (min(Q1,Q2)(next) - α × log_pi)
    │   loss = MSE(Q1, q_target) + MSE(Q2, q_target)
    │
    ├─ Actor update
    │   loss = α × log_pi - min(Q1,Q2)(new_action)
    │
    ├─ Alpha update（自適應 entropy）
    │   loss = -log_α × (log_pi + target_entropy)
    │   target_entropy = -action_dim
    │
    └─ Soft update critic_target
        θ_target = τ × θ + (1-τ) × θ_target   (τ=0.005)
```

### Observation 向量結構

```
obs = [
    window (60 × n_features),   # 15m × 60 = 15hr K線視窗（flatten）
    symbol_embedding (8,),       # 學習的幣種特徵向量
    account_state (4,),          # [balance_ratio, position_side, pnl_ratio, leverage_used]
]
```

技術指標（preprocessor.py）：RSI-14、MACD、MACD Signal、MACD Diff、BB Upper/Mid/Lower/PBand/WBand、ATR-14，全部 Min-Max 正規化。

### Reward 函數

```
r_t = α · SharpeIncrement_t  -  β · MDDPenalty_t  -  γ · TxCost_t

SharpeIncrement = rolling_sharpe(window=20, t) - rolling_sharpe(t-1)
MDDPenalty = max(0, current_drawdown - 0.10)
TxCost = capital_used × fee × leverage

α=1.0  β=0.5  γ=0.001  (configs/env_config.yaml)
```

---

## 回測/分析流程（`python main.py analyze`）

```
valid/analyzer.py::run_analysis(run_id)
    │
    ├─ MultiSymbolDataset.from_config(split="val")   # val = 10% 資料
    ├─ 載入 runs/train/{run_id}/stage1_final.pth
    ├─ 載入 runs/train/{run_id}/stage2_final.pth
    │
    ├─ 逐步推理（deterministic，不 sample）：
    │   for each step in val set:
    │       s1_action = decision_agent.get_deterministic_action(obs)
    │       → { decision: Buy/Sell/Hold, confidence }
    │
    │       aug_obs = [obs | s1_action]
    │       s2_action = position_agent.get_deterministic_action(aug_obs)
    │       → { position_size, leverage, tp_ratio, sl_ratio }
    │
    │       env.step_stage2(s2_action)
    │       → 記錄 balance、step_return
    │
    ├─ 計算績效指標：
    │   Sharpe  = mean(returns) / std(returns) × √N
    │   Sortino = mean(returns) / std(downside_returns) × √N
    │   Max Drawdown = max((peak - value) / peak)
    │   Total Return = (final - initial) / initial
    │
    ├─ 輸出 runs/analyze/{run_id}/performance.png
    │   圖1：Cumulative Return (%)
    │   圖2：Drawdown (%)
    │
    └─ 輸出 runs/analyze/{run_id}/trade_log.csv
        欄位：step, decision, confidence, position_size,
               leverage, take_profit, stop_loss, step_return, balance
```

---

## 即時推理流程（`python main.py detect`）

```
detect/detect.py::detect(symbol, run_id)
    │
    ├─ 抓取最新 N 根 K 線（ccxt，不需 API Key）
    ├─ preprocessor：計算技術指標 + 正規化
    ├─ build_observation_window(idx=-1, window_size=60)
    │
    ├─ Stage 1 推理 → { decision, confidence }
    ├─ Stage 2 推理 → { position_size, leverage, tp, sl }
    │
    └─ 輸出 YAML/JSON 訊號：
        symbol: BTCUSDT
        timestamp: "2026-04-06T12:00:00Z"
        decision: Buy
        confidence: 0.87
        position_size: 0.45
        leverage: 3.0
        take_profit: 0.032
        stop_loss: 0.018
```

`execute_order()` 函式已預留 signature，**Phase 1 未實作**。

---

## 資料分割策略

```
全量資料（2020-01-01 → now，約 175,000 根/幣種）
    ├─ train : 前 80%  → 約 140,000 根（2020 ~ 2024 初）
    ├─ val   : 10%     → 約 17,500 根（2024 初 ~ 2024 中）
    └─ test  : 後 10%  → 約 17,500 根（2024 中 ~ 2025）
```

分割在 `MultiSymbolDataset.__init__()` 依時間序列切割，**不隨機 shuffle**（避免 lookahead bias）。

---

## 模型檔案說明

| 檔案 | 說明 |
|------|------|
| `runs/train/{run_id}/stage1_final.pth` | Stage 1 最終權重（actor + critic + embedding + log_alpha） |
| `runs/train/{run_id}/stage2_final.pth` | Stage 2 最終權重 |
| `runs/train/{run_id}/stage1_ep{N}.pth` | Stage 1 第 N episode checkpoint |
| `runs/train/{run_id}/stage2_ep{N}.pth` | Stage 2 第 N episode checkpoint |
| `runs/train/{run_id}/report.yaml` | 訓練結果摘要（reward、超參數快照） |

---

## 注意事項

- **不需要 `.env` / API Key**：下載歷史資料與訓練推理均為公開數據 + 本地運算
- **禁止 Python for-loop 遍歷 OHLCV**：所有數值計算使用 NumPy/Pandas 向量化
- **Stage 1 / Stage 2 不共用 `step()`**：各自呼叫 `step_stage1()` / `step_stage2()`
- **幣種名稱不可 hardcode** 在 `envs/` 或 `models/` 內，一律透過 `SymbolIndex` 管理
- **混用 `gym` 與 `gymnasium` 會出錯**：統一使用 `gymnasium`
- **`ta` 套件版本**：使用 `>=0.11.0`，與同 conda 環境內的 `finmind` 有衝突（finmind 要求 ~0.5.25），本專案不依賴 finmind，衝突警告可忽略

---

## 開發路線圖

| Phase | 狀態 | 內容 |
|-------|------|------|
| 1 — 資料管線 | ✅ 完成 | fetch、preprocess、dataset |
| 2 — 環境 | ✅ 完成 | gym env、reward、spaces |
| 3 — 模型/演算法 | ✅ 完成 | SAC、networks、agents |
| 4 — 訓練流程 | ✅ 完成 | trainer、logger、checkpoint |
| 5 — 驗證/推理 | ✅ 完成 | analyzer、detect |
| 6 — 前端 Dashboard | ⬜ 未開始 | 可視化訓練曲線與訊號 |
| 7 — 實際下單 | ⬜ 未開始 | execute_order() via Bybit API |
| 8 — Hierarchical RL | ⬜ 未開始 | Stage 1 + 2 聯合訓練 |
