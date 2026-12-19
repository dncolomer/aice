from __future__ import annotations

import numpy as np

from aice.envs.base import StepResult

# Locations
START, CUE, LEFT, RIGHT = 0, 1, 2, 3
# Actions
GO_START, GO_CUE, GO_LEFT, GO_RIGHT = 0, 1, 2, 3
# Observations
BLANK, CUE_LEFT, CUE_RIGHT, REWARD, PUNISH = 0, 1, 2, 3, 4
# Hidden context: which arm is rewarded
CTX_LEFT, CTX_RIGHT = 0, 1


class DiagnosticTMazeEnv:
    """Partially observable T-maze where the cue must be read before acting.

    Hidden context selects which arm yields reward. The cue location is the
    only informative observation. Going to an arm without the cue is a 50/50
    guess. This is the classic active-inference cue-seeking POMDP.
    """

    name = "tmaze"
    n_observations = 5
    n_actions = 4
    max_steps = 3
    cue_action = GO_CUE
    terminal_observations = (REWARD, PUNISH)

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        # Reward is preferred; punish is neutral so a myopic pragmatic policy
        # will gamble on an arm, while EFE still values the cue.
        self.preference_logits = np.array([0.0, 0.0, 0.0, 2.8, 0.0], dtype=np.float32)
        self._loc = START
        self._ctx = CTX_LEFT
        self._t = 0

    def reset(self, seed: int | None = None) -> int:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._ctx = int(self._rng.integers(0, 2))
        self._loc = START
        self._t = 0
        return self._observe()

    def hidden_context(self) -> int:
        return self._ctx

    def step(self, action: int) -> StepResult:
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"invalid action {action}")
        self._loc = action
        self._t += 1
        obs = self._observe()
        reward = 0.0
        done = False
        success = False
        if self._loc in (LEFT, RIGHT):
            success = (self._loc == LEFT and self._ctx == CTX_LEFT) or (
                self._loc == RIGHT and self._ctx == CTX_RIGHT
            )
            reward = 1.0 if success else -1.0
            done = True
        if self._t >= self.max_steps:
            done = True
        return StepResult(
            observation=obs,
            reward=reward,
            done=done,
            info={"success": success, "location": self._loc, "context": self._ctx},
        )

    def _observe(self) -> int:
        if self._loc == CUE:
            return CUE_LEFT if self._ctx == CTX_LEFT else CUE_RIGHT
        if self._loc == LEFT:
            return REWARD if self._ctx == CTX_LEFT else PUNISH
        if self._loc == RIGHT:
            return REWARD if self._ctx == CTX_RIGHT else PUNISH
        return BLANK
