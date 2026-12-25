from __future__ import annotations

from pathlib import Path

from aice.data.schema import SCHEMA_VERSION, TrajectoryRecord, TrajectoryStep
from aice.envs import make_env


def generate_synthetic(
    env_name: str,
    n: int,
    seed: int = 0,
    out_path: str | Path | None = None,
    policy: str = "random",
) -> list[TrajectoryRecord]:
    from aice.agent import PolicyMode
    from aice.config import AICEConfig
    from aice.engine import AICE

    env = make_env(env_name, seed=seed)
    engine = AICE(env, AICEConfig(seed=seed))
    mode = PolicyMode(policy)
    agent = engine.make_agent(mode)
    records: list[TrajectoryRecord] = []
    for i in range(n):
        traj, stats = agent.rollout(seed=seed + i)
        steps = []
        for t, obs in enumerate(traj.observations.tolist()):
            action = int(traj.actions[t]) if t < len(traj.actions) else -1
            reward = float(traj.rewards[t]) if t < len(traj.rewards) else 0.0
            done = bool(traj.dones[t]) if t < len(traj.dones) else False
            steps.append(
                TrajectoryStep(
                    t=t,
                    observation=int(obs),
                    action=None if action < 0 else action,
                    reward=reward,
                    done=done,
                )
            )
        record = TrajectoryRecord(
            schema_version=SCHEMA_VERSION,
            env_name=env_name,
            episode_id=f"{env_name}-{seed + i:05d}",
            seed=seed + i,
            source=f"synthetic:{env_name}:{mode.value}",
            steps=steps,
            success=bool(stats["success"]),
            return_sum=float(stats["return"]),
            hidden_context=None,
            metadata={"policy": mode.value},
        )
        record.validate()
        records.append(record)
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(rec.to_json_line() + "\n")
    return records
