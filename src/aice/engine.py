from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from aice.agent import ActiveInferenceAgent, PolicyMode
from aice.config import AICEConfig
from aice.data.replay import ReplayBuffer
from aice.envs.base import DiscretePOMDP
from aice.models.vfe import vfe_loss
from aice.models.world_model import GenerativeWorldModel


class AICE:
    """Learned Active Inference Cognitive Engine.

    Holds the generative world model, trains it by minimizing variational
    free energy on replay trajectories, and exposes closed-loop control.
    """

    def __init__(self, env: DiscretePOMDP, config: AICEConfig | None = None) -> None:
        self.env = env
        self.config = config or AICEConfig()
        self.device = torch.device(self.config.device)
        self.model = GenerativeWorldModel(
            n_observations=env.n_observations,
            n_actions=env.n_actions,
            latent_dim=self.config.latent_dim,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate
        )
        self.replay = ReplayBuffer()
        self.rng = np.random.default_rng(self.config.seed)
        self.last_metrics: dict[str, float] = {}

    def seed(self, seed: int) -> None:
        self.config.seed = seed
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

    def collect(
        self,
        n_episodes: int,
        mode: PolicyMode = PolicyMode.RANDOM,
        start_seed: int = 0,
    ) -> list[dict]:
        agent = ActiveInferenceAgent(
            self.model, self.env, self.config, mode=mode, rng=self.rng
        )
        stats = []
        for i in range(n_episodes):
            traj, info = agent.rollout(seed=start_seed + i)
            self.replay.add(traj)
            stats.append(info)
        return stats

    def train_epochs(self, epochs: int) -> dict[str, float]:
        if not self.replay:
            raise RuntimeError("cannot train without replay data")
        self.model.train()
        history: list[float] = []
        recon_hist: list[float] = []
        kl_hist: list[float] = []
        n_batches = max(4, len(self.replay) // self.config.batch_size)
        for _ in range(epochs):
            epoch_fe = 0.0
            epoch_rec = 0.0
            epoch_kl = 0.0
            for _ in range(n_batches):
                batch = self.replay.sample_batch(
                    self.config.batch_size, self.rng, self.device
                )
                metrics = vfe_loss(
                    self.model,
                    batch["observations"],
                    batch["actions"],
                    batch["mask"],
                    kl_beta=self.config.kl_beta,
                )
                self.optimizer.zero_grad(set_to_none=True)
                metrics["free_energy"].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()
                epoch_fe += float(metrics["free_energy"].item())
                epoch_rec += float(metrics["reconstruction"].item())
                epoch_kl += float(metrics["kl"].item())
            history.append(epoch_fe / n_batches)
            recon_hist.append(epoch_rec / n_batches)
            kl_hist.append(epoch_kl / n_batches)
        self.last_metrics = {
            "free_energy": history[-1],
            "reconstruction": recon_hist[-1],
            "kl": kl_hist[-1],
            "free_energy_first": history[0],
        }
        return self.last_metrics

    def closed_loop_train(
        self,
        warmup_episodes: int,
        closed_loop_episodes: int,
        train_epochs: int,
        closed_loop_epochs: int,
        start_seed: int = 0,
    ) -> dict[str, float]:
        self.collect(warmup_episodes, PolicyMode.RANDOM, start_seed=start_seed)
        metrics = self.train_epochs(train_epochs)
        if closed_loop_episodes > 0:
            self.collect(
                closed_loop_episodes,
                PolicyMode.ACTIVE_INFERENCE,
                start_seed=start_seed + warmup_episodes,
            )
            if closed_loop_epochs > 0:
                metrics = self.train_epochs(closed_loop_epochs)
        return metrics

    def make_agent(self, mode: PolicyMode) -> ActiveInferenceAgent:
        return ActiveInferenceAgent(
            self.model, self.env, self.config, mode=mode, rng=self.rng
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "config": self.config.__dict__,
                "env_name": self.env.name,
                "n_observations": self.env.n_observations,
                "n_actions": self.env.n_actions,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        try:
            payload = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location=self.device)
        self.model.load_state_dict(payload["model"])
