from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from aice.config import AICEConfig, TrainConfig
from aice.engine import AICE
from aice.envs import make_env
from aice.eval import evaluate


def run_training(cfg: TrainConfig) -> dict[str, Any]:
    env = make_env(cfg.env_name, seed=cfg.seed)
    engine_cfg = AICEConfig(seed=cfg.seed)
    if cfg.env_name == "orbital":
        engine_cfg = engine_cfg.with_updates(
            planning_horizon=2,
            max_policy_branching=5,
            latent_dim=16,
            hidden_dim=48,
            learning_rate=8e-3,
        )
    else:
        engine_cfg = engine_cfg.with_updates(
            planning_horizon=2,
            max_policy_branching=4,
            latent_dim=12,
            hidden_dim=48,
            learning_rate=8e-3,
        )
    engine = AICE(env, engine_cfg)
    engine.seed(cfg.seed)
    t0 = time.perf_counter()
    train_metrics = engine.closed_loop_train(
        warmup_episodes=cfg.warmup_episodes,
        closed_loop_episodes=cfg.closed_loop_episodes,
        train_epochs=cfg.train_epochs,
        closed_loop_epochs=cfg.closed_loop_epochs,
        start_seed=cfg.seed,
    )
    elapsed = time.perf_counter() - t0
    eval_report = evaluate(engine, n_episodes=cfg.eval_episodes, start_seed=50_000 + cfg.seed)
    if cfg.checkpoint_path:
        engine.save(cfg.checkpoint_path)
    payload = {
        "env": cfg.env_name,
        "seed": cfg.seed,
        "training": {
            **train_metrics,
            "wall_time_sec": round(elapsed, 3),
            "warmup_episodes": cfg.warmup_episodes,
            "closed_loop_episodes": cfg.closed_loop_episodes,
            "replay_size": len(engine.replay),
        },
        "evaluation": eval_report,
    }
    return payload


def run_benchmark(seed: int = 0, out_path: str | Path | None = None) -> dict[str, Any]:
    results: dict[str, Any] = {
        "version": "0.1.0",
        "seed": seed,
        "device": "cpu",
        "envs": {},
    }
    for env_name, train_kwargs in (
        (
            "tmaze",
            dict(
                warmup_episodes=280,
                closed_loop_episodes=40,
                train_epochs=24,
                closed_loop_epochs=0,
                eval_episodes=80,
            ),
        ),
        (
            "orbital",
            dict(
                warmup_episodes=300,
                closed_loop_episodes=40,
                train_epochs=24,
                closed_loop_epochs=0,
                eval_episodes=80,
            ),
        ),
    ):
        cfg = TrainConfig(env_name=env_name, seed=seed, **train_kwargs)
        payload = run_training(cfg)
        results["envs"][env_name] = payload
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2) + "\n")
    return results
