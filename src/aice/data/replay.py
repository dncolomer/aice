from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from aice.data.schema import TrajectoryRecord


@dataclass
class Trajectory:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    success: bool = False

    @property
    def length(self) -> int:
        return int(self.observations.shape[0])


@dataclass
class ReplayBuffer:
    trajectories: list[Trajectory] = field(default_factory=list)

    def add(self, trajectory: Trajectory) -> None:
        self.trajectories.append(trajectory)

    def extend(self, trajectories: list[Trajectory]) -> None:
        self.trajectories.extend(trajectories)

    def __len__(self) -> int:
        return len(self.trajectories)

    def add_record(self, record: TrajectoryRecord) -> None:
        obs = np.array([s.observation for s in record.steps], dtype=np.int64)
        actions = np.array(
            [(-1 if s.action is None else s.action) for s in record.steps],
            dtype=np.int64,
        )
        rewards = np.array([s.reward for s in record.steps], dtype=np.float32)
        dones = np.array([s.done for s in record.steps], dtype=np.bool_)
        self.add(
            Trajectory(
                observations=obs,
                actions=actions,
                rewards=rewards,
                dones=dones,
                success=record.success,
            )
        )

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if not self.trajectories:
            raise ValueError("replay buffer is empty")
        idx = rng.integers(0, len(self.trajectories), size=batch_size)
        chosen = [self.trajectories[int(i)] for i in idx]
        max_t = max(tr.length for tr in chosen)
        obs = np.zeros((batch_size, max_t), dtype=np.int64)
        actions = np.full((batch_size, max_t), -1, dtype=np.int64)
        mask = np.zeros((batch_size, max_t), dtype=np.float32)
        for i, tr in enumerate(chosen):
            t = tr.length
            obs[i, :t] = tr.observations
            actions[i, :t] = tr.actions
            mask[i, :t] = 1.0
        return {
            "observations": torch.as_tensor(obs, device=device),
            "actions": torch.as_tensor(actions, device=device),
            "mask": torch.as_tensor(mask, device=device),
        }
