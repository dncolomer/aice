from __future__ import annotations

import numpy as np

from aice.envs.base import StepResult

HUB, DIAG, THERMAL, ATTITUDE, POWER = 0, 1, 2, 3, 4
IDLE, TELE_T, TELE_A, TELE_P, SUCCESS, FAIL = 0, 1, 2, 3, 4, 5
FAULT_THERMAL, FAULT_ATTITUDE, FAULT_POWER = 0, 1, 2
REPAIR_FOR_FAULT = {FAULT_THERMAL: THERMAL, FAULT_ATTITUDE: ATTITUDE, FAULT_POWER: POWER}


class OrbitalDiagnosticEnv:
    """Multi-step fault-isolation POMDP inspired by orbital maintenance.

    A hidden subsystem fault (thermal, attitude, or power) must be identified
    at the diagnostic array before a committed repair. Repairing the wrong
    bay fails the episode. Epistemic value of the diagnostic observation is
    required for reliable success. The setting is synthetic and spoiler-free
    relative to Observatory-K.
    """

    name = "orbital"
    n_observations = 6
    n_actions = 5
    max_steps = 4
    cue_action = DIAG
    terminal_observations = (SUCCESS, FAIL)

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self.preference_logits = np.array(
            [0.0, 0.0, 0.0, 0.0, 2.8, 0.0], dtype=np.float32
        )
        self._loc = HUB
        self._fault = FAULT_THERMAL
        self._t = 0

    def reset(self, seed: int | None = None) -> int:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._fault = int(self._rng.integers(0, 3))
        self._loc = HUB
        self._t = 0
        return self._observe()

    def hidden_context(self) -> int:
        return self._fault

    def step(self, action: int) -> StepResult:
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"invalid action {action}")
        self._loc = action
        self._t += 1
        obs = self._observe()
        reward = 0.0
        done = False
        success = False
        if self._loc in (THERMAL, ATTITUDE, POWER):
            success = REPAIR_FOR_FAULT[self._fault] == self._loc
            reward = 1.0 if success else -1.0
            done = True
        if self._t >= self.max_steps:
            done = True
        return StepResult(
            observation=obs,
            reward=reward,
            done=done,
            info={"success": success, "location": self._loc, "fault": self._fault},
        )

    def _observe(self) -> int:
        if self._loc == DIAG:
            return {FAULT_THERMAL: TELE_T, FAULT_ATTITUDE: TELE_A, FAULT_POWER: TELE_P}[
                self._fault
            ]
        if self._loc in (THERMAL, ATTITUDE, POWER):
            if REPAIR_FOR_FAULT[self._fault] == self._loc:
                return SUCCESS
            return FAIL
        return IDLE
