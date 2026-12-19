from __future__ import annotations

from enum import Enum

import numpy as np
import torch

from aice.config import AICEConfig
from aice.data.replay import Trajectory
from aice.envs.base import DiscretePOMDP
from aice.inference.beliefs import BeliefState
from aice.models.world_model import GenerativeWorldModel
from aice.planning.efe import ExpectedFreeEnergyPlanner


class PolicyMode(str, Enum):
    ACTIVE_INFERENCE = "active_inference"
    RANDOM = "random"
    PRAGMATIC = "pragmatic"


class ActiveInferenceAgent:
    """Closed-loop agent: infer beliefs, then select actions with EFE."""

    def __init__(
        self,
        model: GenerativeWorldModel,
        env: DiscretePOMDP,
        config: AICEConfig,
        mode: PolicyMode = PolicyMode.ACTIVE_INFERENCE,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.model = model
        self.env = env
        self.config = config
        self.mode = mode
        self.device = torch.device(config.device)
        self.rng = rng or np.random.default_rng(config.seed)
        self.beliefs = BeliefState(model, self.device)
        epi = config.epistemic_weight
        prag = config.pragmatic_weight
        horizon = config.planning_horizon
        if mode == PolicyMode.PRAGMATIC:
            epi, prag, horizon = 0.0, config.pragmatic_weight, 1
        if mode == PolicyMode.RANDOM:
            epi, prag = 0.0, 0.0
        terminals = tuple(getattr(env, "terminal_observations", ()))
        self.planner = ExpectedFreeEnergyPlanner(
            model=model,
            preference_logits=env.preference_logits,
            n_actions=env.n_actions,
            horizon=horizon,
            epistemic_weight=epi,
            pragmatic_weight=prag,
            max_branching=min(config.max_policy_branching, env.n_actions),
            terminal_observations=terminals,
            device=self.device,
        )

    def reset_beliefs(self) -> None:
        self.beliefs.reset()

    def act(self, observation: int, prev_action: int | None) -> tuple[int, dict]:
        self.beliefs.update(observation, prev_action)
        if self.mode == PolicyMode.RANDOM:
            action = int(self.rng.integers(0, self.env.n_actions))
            return action, {
                "policy": self.mode.value,
                "belief_entropy": self.beliefs.entropy(),
                "g": 0.0,
            }
        action, info = self.planner.select(self.beliefs.probs)
        info["policy"] = self.mode.value
        info["belief_entropy"] = self.beliefs.entropy()
        return action, info

    def rollout(
        self,
        max_steps: int | None = None,
        seed: int | None = None,
    ) -> tuple[Trajectory, dict]:
        self.model.eval()
        self.reset_beliefs()
        obs = self.env.reset(seed=seed)
        max_steps = max_steps or self.env.max_steps
        observations = [int(obs)]
        actions: list[int] = []
        rewards: list[float] = []
        dones: list[bool] = []
        entropies: list[float] = []
        prev_action: int | None = None
        success = False
        sought_cue = False
        for t in range(max_steps):
            action, info = self.act(int(obs), prev_action)
            if t == 0 and self.env.cue_action is not None:
                sought_cue = action == self.env.cue_action
            result = self.env.step(action)
            observations.append(int(result.observation))
            actions.append(int(action))
            rewards.append(float(result.reward))
            dones.append(bool(result.done))
            entropies.append(float(info["belief_entropy"]))
            success = bool(result.info.get("success", False))
            obs = result.observation
            prev_action = action
            if result.done:
                break
        # Align action to observation length (last obs has no outgoing action).
        actions.append(-1)
        rewards.append(0.0)
        dones.append(True)
        traj = Trajectory(
            observations=np.array(observations, dtype=np.int64),
            actions=np.array(actions, dtype=np.int64),
            rewards=np.array(rewards, dtype=np.float32),
            dones=np.array(dones, dtype=np.bool_),
            success=success,
        )
        stats = {
            "success": success,
            "return": float(traj.rewards.sum()),
            "cue_seek": sought_cue,
            "final_entropy": entropies[-1] if entropies else None,
            "n_steps": int(len(observations) - 1),
        }
        return traj, stats
