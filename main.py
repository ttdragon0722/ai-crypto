"""
main.py
-------
Unified CLI entry point for the Crypto DRL Trading System.

Commands:
    download   — fetch OHLCV data from Bybit
    train      — run full two-stage SAC training
    analyze    — validate models on val/test split
    detect     — real-time inference for one symbol
    check-env  — gymnasium env sanity check
"""
from __future__ import annotations

import argparse
import sys


def cmd_download(args: argparse.Namespace) -> None:
    from data.fetch_bybit_data import fetch_all_symbols
    fetch_all_symbols(
        config_path=args.data_config,
        symbols=args.symbols or None,
        start=args.start or None,
        end=args.end or None,
        timeframe=args.timeframe or None,
        force=args.force,
    )


def cmd_train(args: argparse.Namespace) -> None:
    from train.trainer import train
    train(
        train_cfg_path=args.train_config,
        data_cfg_path=args.data_config,
        env_cfg_path=args.env_config,
        run_id=args.run_id or None,
        stage1_episodes=args.stage1_episodes,
        stage2_episodes=args.stage2_episodes,
        resume_from=args.resume_from or None,
        num_workers=args.workers,
        stage2_only=args.stage2_only,
        stage1_ckpt=args.stage1_ckpt or None,
    )


def cmd_analyze(args: argparse.Namespace) -> None:
    from valid.analyzer import run_analysis
    stats = run_analysis(
        run_id=args.run_id,
        data_cfg_path=args.data_config,
        env_cfg_path=args.env_config,
        train_cfg_path=args.train_config,
        output_dir=args.output,
        split=args.split,
        symbol=args.symbol or None,
    )
    import pprint
    pprint.pprint(stats)


def cmd_detect(args: argparse.Namespace) -> None:
    from detect.detect import detect
    import yaml

    signal = detect(
        symbol=args.symbol,
        run_id=args.run_id,
        train_cfg_path=args.train_config,
        data_cfg_path=args.data_config,
        env_cfg_path=args.env_config,
        output_format=args.format,
        output_path=args.output,
    )
    print(yaml.dump(signal, default_flow_style=False))


def cmd_check_env(args: argparse.Namespace) -> None:
    """Quick gymnasium env sanity check."""
    from gymnasium.utils.env_checker import check_env
    from data.dataset import MultiSymbolDataset
    from envs.crypto_trading_env import CryptoTradingEnv, Stage
    import yaml

    with open(args.env_config, "r", encoding="utf-8") as f:
        env_cfg = yaml.safe_load(f)

    dataset = MultiSymbolDataset.from_config(args.data_config, split="train")
    obs_cfg = env_cfg["observation"]
    emb_cfg = env_cfg["embedding"]
    rew_cfg = env_cfg["reward"]
    env_params = env_cfg["env"]

    env = CryptoTradingEnv(
        dataset=dataset,
        window_size=obs_cfg["window_size"],
        embedding_dim=emb_cfg["dim"],
        account_state_dim=obs_cfg["account_state_dim"],
        initial_balance=env_params["initial_balance"],
        trading_fee=env_params["trading_fee"],
        direction_threshold=env_params["direction_threshold"],
        reward_cfg={k: rew_cfg[k] for k in ("alpha", "beta", "gamma", "mdd_threshold", "sharpe_window")},
        stage=Stage.DECISION,
    )
    check_env(env)
    print("[check-env] Stage 1 OK")

    env.set_stage(Stage.POSITION)
    check_env(env)
    print("[check-env] Stage 2 OK")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Crypto DRL Trading System CLI",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-config", default="configs/data_config.yaml")
    common.add_argument("--env-config", default="configs/env_config.yaml")
    common.add_argument("--train-config", default="configs/train_config.yaml")

    sub = parser.add_subparsers(dest="command", required=True)

    # download
    p_dl = sub.add_parser("download", parents=[common], help="Fetch OHLCV from Bybit")
    p_dl.add_argument("--symbols", nargs="+", default=None,
                      metavar="SYM", help="Override symbol list, e.g. BTCUSDT ETHUSDT")
    p_dl.add_argument("--start", default=None,
                      metavar="DATE", help="Start date YYYY-MM-DD (overrides config)")
    p_dl.add_argument("--end", default=None,
                      metavar="DATE", help="End date YYYY-MM-DD (overrides config, default=now)")
    p_dl.add_argument("--timeframe", default=None,
                      choices=["1m", "5m", "15m", "30m", "1h", "4h", "1d"],
                      help="Override timeframe (default from config)")
    p_dl.add_argument("--force", action="store_true",
                      help="Force re-download even if cache exists")

    # train
    p_tr = sub.add_parser("train", parents=[common], help="Run SAC training (Stage 1 + 2)")
    p_tr.add_argument("--run-id", default=None,
                      help="Custom run ID (default: auto timestamp)")
    p_tr.add_argument("--stage1-episodes", type=int, default=None,
                      metavar="N", help="Override Stage 1 episode count")
    p_tr.add_argument("--stage2-episodes", type=int, default=None,
                      metavar="N", help="Override Stage 2 episode count")
    p_tr.add_argument("--resume-from", default=None,
                      metavar="DIR", help="Resume from checkpoint directory")
    p_tr.add_argument("--workers", type=int, default=8,
                      metavar="N", help="CPU threads for PyTorch intra-op parallelism (default: 8)")
    p_tr.add_argument("--stage2-only", action="store_true",
                      help="Skip Stage 1 training; use --stage1-ckpt as the frozen model")
    p_tr.add_argument("--stage1-ckpt", default=None,
                      metavar="PATH", help="Path to Stage 1 .pth checkpoint (required with --stage2-only)")

    # analyze
    p_an = sub.add_parser("analyze", parents=[common], help="Validate models on val/test split")
    p_an.add_argument("--run-id", required=True, help="Training run ID")
    p_an.add_argument("--split", default="val", choices=["val", "test"],
                      help="Which data split to evaluate on (default: val)")
    p_an.add_argument("--symbol", default=None,
                      help="Evaluate on a single symbol only (default: all)")
    p_an.add_argument("--output", default=None,
                      metavar="DIR", help="Output directory for charts (default: runs/analyze/<run-id>)")

    # detect
    p_dt = sub.add_parser("detect", parents=[common], help="Real-time inference for one symbol")
    p_dt.add_argument("--symbol", required=True, help="e.g. BTCUSDT")
    p_dt.add_argument("--run-id", required=True, help="Training run ID")
    p_dt.add_argument("--format", default="yaml", choices=["yaml", "json"],
                      help="Output format (default: yaml)")
    p_dt.add_argument("--output", default=None,
                      metavar="FILE", help="Write signal to file instead of stdout")

    # check-env
    sub.add_parser("check-env", parents=[common], help="Run gymnasium env checker (both stages)")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "download": cmd_download,
        "train": cmd_train,
        "analyze": cmd_analyze,
        "detect": cmd_detect,
        "check-env": cmd_check_env,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
