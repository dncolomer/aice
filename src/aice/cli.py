from __future__ import annotations

import argparse
import json
from pathlib import Path

from aice import __version__
from aice.config import TrainConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aice",
        description="Active Inference Cognitive Engine (AICE) command line.",
    )
    parser.add_argument("--version", action="version", version=f"aice {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train the learned world model and evaluate.")
    train.add_argument("--env", default="tmaze", choices=["tmaze", "orbital", "all"])
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--warmup-episodes", type=int, default=280)
    train.add_argument("--closed-loop-episodes", type=int, default=40)
    train.add_argument("--epochs", type=int, default=24)
    train.add_argument("--eval-episodes", type=int, default=80)
    train.add_argument("--checkpoint", default="artifacts/aice.pt")
    train.add_argument("--benchmark", default="benchmarks/synthetic_v0_1.json")

    ev = sub.add_parser("eval", help="Evaluate a saved checkpoint.")
    ev.add_argument("--env", default="tmaze", choices=["tmaze", "orbital"])
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--eval-episodes", type=int, default=80)

    gen = sub.add_parser(
        "generate-synthetic",
        help="Write synthetic JSONL trajectories (offline or via Grok).",
    )
    gen.add_argument("--env", default="tmaze", choices=["tmaze", "orbital"])
    gen.add_argument("--n", type=int, default=16)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--out", default="artifacts/synthetic.jsonl")
    gen.add_argument(
        "--grok",
        action="store_true",
        help="Use Grok when XAI_API_KEY is set, otherwise the offline fallback.",
    )
    gen.add_argument("--policy", default="random", choices=["random", "active_inference", "pragmatic"])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        from aice.train import run_benchmark, run_training

        if args.env == "all":
            payload = run_benchmark(seed=args.seed, out_path=args.benchmark)
        else:
            cfg = TrainConfig(
                env_name=args.env,
                seed=args.seed,
                warmup_episodes=args.warmup_episodes,
                closed_loop_episodes=args.closed_loop_episodes,
                train_epochs=args.epochs,
                closed_loop_epochs=0,
                eval_episodes=args.eval_episodes,
                checkpoint_path=args.checkpoint,
            )
            payload = run_training(cfg)
            path = Path(args.benchmark)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"version": "0.1.0", "envs": {args.env: payload}}, indent=2) + "\n")
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "eval":
        from aice.engine import AICE
        from aice.envs import make_env
        from aice.eval import evaluate
        from aice.config import AICEConfig

        env = make_env(args.env, seed=args.seed)
        engine = AICE(env, AICEConfig(seed=args.seed))
        engine.load(args.checkpoint)
        report = evaluate(engine, n_episodes=args.eval_episodes, start_seed=50_000)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "generate-synthetic":
        from aice.synthetic.generate import generate_synthetic
        from aice.synthetic.grok_generator import GrokSyntheticGenerator

        if args.grok:
            recs = GrokSyntheticGenerator().generate(
                env_name=args.env, n=args.n, seed=args.seed, out_path=args.out
            )
        else:
            recs = generate_synthetic(
                env_name=args.env,
                n=args.n,
                seed=args.seed,
                out_path=args.out,
                policy=args.policy,
            )
        print(json.dumps({"wrote": args.out, "n": len(recs)}))
        return 0
    parser.error(f"unknown command {args.command}")
    return 2
