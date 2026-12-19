from __future__ import annotations

from typing import Any

import numpy as np

from aice.agent import PolicyMode
from aice.engine import AICE


def evaluate(
    engine: AICE,
    n_episodes: int,
    start_seed: int = 10_000,
    modes: tuple[PolicyMode, ...] = (
        PolicyMode.ACTIVE_INFERENCE,
        PolicyMode.RANDOM,
        PolicyMode.PRAGMATIC,
    ),
) -> dict[str, Any]:
    report: dict[str, Any] = {"n_episodes": n_episodes, "modes": {}}
    for mode in modes:
        agent = engine.make_agent(mode)
        successes = []
        returns = []
        cue = []
        for i in range(n_episodes):
            _, stats = agent.rollout(seed=start_seed + i)
            successes.append(float(stats["success"]))
            returns.append(float(stats["return"]))
            cue.append(float(stats["cue_seek"]))
        report["modes"][mode.value] = {
            "success_rate": float(np.mean(successes)),
            "mean_return": float(np.mean(returns)),
            "cue_seek_rate": float(np.mean(cue)),
        }
    return report


def epistemic_improves_success(report: dict[str, Any], margin: float = 0.05) -> bool:
    modes = report["modes"]
    ai = modes["active_inference"]["success_rate"]
    rnd = modes["random"]["success_rate"]
    return ai > rnd + margin
