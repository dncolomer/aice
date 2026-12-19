from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class StepResult:
    observation: int
    reward: float
    done: bool
    info: dict


class DiscretePOMDP(Protocol):
    name: str
    n_observations: int
    n_actions: int
    max_steps: int
    preference_logits: np.ndarray
    cue_action: int | None

    def reset(self, seed: int | None = None) -> int: ...

    def step(self, action: int) -> StepResult: ...

    def hidden_context(self) -> int: ...
