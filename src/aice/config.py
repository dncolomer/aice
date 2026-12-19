from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AICEConfig:
    """Hyperparameters for the learned active inference engine."""

    latent_dim: int = 16
    hidden_dim: int = 48
    learning_rate: float = 8e-3
    batch_size: int = 32
    seed: int = 0
    epistemic_weight: float = 1.25
    pragmatic_weight: float = 1.0
    planning_horizon: int = 3
    max_policy_branching: int = 4
    kl_beta: float = 0.25
    device: str = "cpu"

    def with_updates(self, **kwargs: object) -> "AICEConfig":
        data = self.__dict__.copy()
        data.update(kwargs)
        return AICEConfig(**data)


@dataclass
class TrainConfig:
    env_name: str = "tmaze"
    seed: int = 0
    warmup_episodes: int = 160
    closed_loop_episodes: int = 80
    train_epochs: int = 12
    closed_loop_epochs: int = 6
    eval_episodes: int = 80
    max_steps: int | None = None
    checkpoint_path: str | None = None
    benchmark_path: str | None = None
    extra: dict[str, object] = field(default_factory=dict)
