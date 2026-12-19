from aice.envs.base import DiscretePOMDP, StepResult
from aice.envs.orbital import OrbitalDiagnosticEnv
from aice.envs.tmaze import DiagnosticTMazeEnv

ENV_REGISTRY = {
    "tmaze": DiagnosticTMazeEnv,
    "orbital": OrbitalDiagnosticEnv,
}


def make_env(name: str, seed: int = 0) -> DiscretePOMDP:
    try:
        cls = ENV_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown env {name!r}; available: {sorted(ENV_REGISTRY)}"
        ) from exc
    return cls(seed=seed)


__all__ = [
    "DiscretePOMDP",
    "DiagnosticTMazeEnv",
    "OrbitalDiagnosticEnv",
    "StepResult",
    "make_env",
    "ENV_REGISTRY",
]
