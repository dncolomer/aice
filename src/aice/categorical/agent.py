"""Step API for a caller-supplied categorical active-inference agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from aice.categorical.infer import (
    DEFAULT_MAX_POLICIES,
    expected_states,
    infer_states,
    learn_dirichlet,
    parse_observation,
    policy_prior,
    score_policies,
)
from aice.categorical.math import Mulberry32, as_f64, softmax
from aice.categorical.phenotype import (
    ComputationalPhenotype,
    resolve_phenotype,
)
from aice.categorical.model import (
    CategoricalModel,
    ModelError,
    apply_dirichlet_params,
    copy_model,
    model_from_dict,
    model_to_dict,
)


@dataclass
class StepResult:
    action: int
    beliefs: list[list[float]]
    free_energy: float
    policies: list[dict[str, Any]]
    q_pi: list[float]
    action_probs: list[float]
    explanation: dict[str, Any]


@dataclass
class AgentConfig:
    seed: int = 0
    horizon: int = 1
    policy_precision: float = 16.0
    epistemic_weight: float = 1.0
    pragmatic_weight: float = 1.0
    habit_prior_strength: float = 1.0
    action_temperature: float = 0.0
    learning: bool = False
    learning_rate: float = 1.0
    forget: float = 0.0
    max_policies: int = DEFAULT_MAX_POLICIES
    inference_iterations: int = 16
    phenotype_id: str | None = None


class CategoricalAgent:
    """Discrete-state active inference: observation in, beliefs and action out."""

    def __init__(
        self,
        model: CategoricalModel,
        config: AgentConfig | None = None,
        **kwargs: Any,
    ) -> None:
        self.model = copy_model(model)
        phenotype_spec = kwargs.pop("phenotype", None)
        if phenotype_spec is not None and config is None:
            p = resolve_phenotype(phenotype_spec)
            cfg = AgentConfig(
                horizon=p.horizon,
                policy_precision=p.policy_precision,
                epistemic_weight=p.epistemic_weight,
                pragmatic_weight=p.pragmatic_weight,
                habit_prior_strength=p.habit_prior_strength,
                action_temperature=p.action_temperature,
                inference_iterations=p.inference_iterations,
                phenotype_id=p.id,
            )
        else:
            cfg = config or AgentConfig()
            if phenotype_spec is not None:
                p = resolve_phenotype(phenotype_spec)
                cfg.phenotype_id = p.id
        for k, v in kwargs.items():
            if not hasattr(cfg, k):
                raise ModelError(f"unknown agent option {k!r}")
            setattr(cfg, k, v)
        self.config = cfg
        if self.config.learning:
            self._ensure_dirichlet()
            apply_dirichlet_params(self.model)
        self.rng = Mulberry32(self.config.seed)
        self.beliefs = [as_f64(d).copy() for d in self.model.D]
        self._prev_qs: list[np.ndarray] | None = None
        self._last_action: int | None = None
        self._started = False
        self.t = 0

    def _ensure_dirichlet(self) -> None:
        if self.model.pA is None:
            self.model.pA = [np.array(a, dtype=np.float64, copy=True) for a in self.model.A]
        if self.model.pB is None:
            self.model.pB = [np.array(b, dtype=np.float64, copy=True) for b in self.model.B]
        if self.model.pD is None:
            self.model.pD = [np.array(d, dtype=np.float64, copy=True) for d in self.model.D]

    def reset(self) -> None:
        if self.model.pD is not None:
            self.beliefs = [p / p.sum() for p in self.model.pD]
            self.model.D = [q.copy() for q in self.beliefs]
        else:
            self.beliefs = [as_f64(d).copy() for d in self.model.D]
        self._prev_qs = None
        self._last_action = None
        self._started = False
        self.t = 0

    def update_model(
        self,
        *,
        A: list[Any] | None = None,
        B: list[Any] | None = None,
        C: list[Any] | None = None,
        D: list[Any] | None = None,
        E: Any | None = None,
        action_costs: Any | None = None,
        pA: list[Any] | None = None,
        pB: list[Any] | None = None,
        pD: list[Any] | None = None,
    ) -> None:
        """Replace tensors that the caller wants to change between steps."""
        data = model_to_dict(self.model)
        if A is not None:
            data["A"] = A
        if B is not None:
            data["B"] = B
        if C is not None:
            data["C"] = C
        if D is not None:
            data["D"] = D
        if E is not None:
            data["E"] = E
        if action_costs is not None:
            data["action_costs"] = action_costs
        if pA is not None:
            data["pA"] = pA
        if pB is not None:
            data["pB"] = pB
        if pD is not None:
            data["pD"] = pD
        keep_beliefs = self.beliefs
        started = self._started
        prev = self._prev_qs
        last = self._last_action
        t = self.t
        rng_state = self.rng.to_state()
        self.model = model_from_dict(data)
        self.beliefs = keep_beliefs
        self._started = started
        self._prev_qs = prev
        self._last_action = last
        self.t = t
        self.rng = Mulberry32.from_state(rng_state)

    def step(
        self,
        observation: int | Sequence[int],
        available_actions: Sequence[int] | None = None,
    ) -> StepResult:
        obs = parse_observation(observation, self.model.n_modalities)
        if self._started and self._last_action is not None:
            prior = expected_states(self.beliefs, self.model.B, self._last_action)
        else:
            prior = [as_f64(d).copy() for d in self.model.D]

        qs, fe = infer_states(
            self.model, obs, prior, num_iter=self.config.inference_iterations
        )

        if self.config.learning:
            self._ensure_dirichlet()
            learn_dirichlet(
                self.model,
                obs,
                qs,
                qs_prev=self.beliefs if self._started else None,
                action=self._last_action if self._started else None,
                lr=self.config.learning_rate,
                forget=self.config.forget,
            )

        scores = score_policies(
            self.model,
            qs,
            horizon=self.config.horizon,
            max_policies=self.config.max_policies,
            seed=self.config.seed,
            learn_params=self.config.learning,
            available_actions=available_actions,
            epistemic_weight=self.config.epistemic_weight,
            pragmatic_weight=self.config.pragmatic_weight,
        )
        e = policy_prior(self.model, [s.actions for s in scores])
        logits = self.config.policy_precision * np.array(
            [s.neg_efe for s in scores], dtype=np.float64
        ) + self.config.habit_prior_strength * np.log(e + 1e-16)
        q_pi = softmax(logits)

        n_actions = self.model.n_actions
        action_probs = np.zeros(n_actions, dtype=np.float64)
        for p, s in zip(q_pi, scores):
            action_probs[s.actions[0]] += float(p)
        if available_actions is not None:
            allow = np.zeros(n_actions, dtype=np.float64)
            for a in available_actions:
                allow[int(a)] = 1.0
            action_probs = action_probs * allow
            z = action_probs.sum()
            if z <= 0:
                raise ModelError("all available actions have probability 0")
            action_probs = action_probs / z

        temp = float(self.config.action_temperature)
        if temp <= 0:
            action = int(np.argmax(action_probs))
        else:
            sample_logits = np.log(action_probs + 1e-16) / temp
            action = self.rng.categorical(softmax(sample_logits))

        ranked = sorted(scores, key=lambda s: s.efe)
        best = ranked[0]
        explanation = {
            "chosen_action": action,
            "selection": "argmax_action_marginal" if temp <= 0 else "softmax_sample",
            "best_policy": best.actions,
            "best_policy_efe": best.efe,
            "chosen_action_prob": float(action_probs[action]),
            "free_energy": fe,
            "pragmatic_value": best.pragmatic,
            "state_info_gain": best.state_info_gain,
            "param_info_gain": best.param_info_gain,
            "policy_precision": self.config.policy_precision,
            "epistemic_weight": self.config.epistemic_weight,
            "pragmatic_weight": self.config.pragmatic_weight,
            "habit_prior_strength": self.config.habit_prior_strength,
            "action_temperature": temp,
            **({"phenotype_id": self.config.phenotype_id} if self.config.phenotype_id else {}),
            "n_policies": len(scores),
            "max_policies": self.config.max_policies,
            "horizon": self.config.horizon,
            "why": (
                f"Action {action} is the first step of policies with total posterior "
                f"mass {action_probs[action]:.4f}. The lowest-EFE policy is {best.actions} "
                f"(EFE={best.efe:.4f}: pragmatic={best.pragmatic:.4f}, "
                f"state IG={best.state_info_gain:.4f}, param IG={best.param_info_gain:.4f})."
            ),
        }

        self._prev_qs = [q.copy() for q in self.beliefs]
        self.beliefs = qs
        self._last_action = action
        self._started = True
        self.t += 1

        return StepResult(
            action=action,
            beliefs=[q.tolist() for q in qs],
            free_energy=fe,
            policies=[
                {
                    "actions": s.actions,
                    "efe": s.efe,
                    "neg_efe": s.neg_efe,
                    "pragmatic": s.pragmatic,
                    "state_info_gain": s.state_info_gain,
                    "param_info_gain": s.param_info_gain,
                    "action_cost": s.action_cost,
                    "q_pi": float(q_pi[i]),
                }
                for i, s in enumerate(scores)
            ],
            q_pi=q_pi.tolist(),
            action_probs=action_probs.tolist(),
            explanation=explanation,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": "aice.categorical.agent.v1",
            "model": model_to_dict(self.model),
            "config": {
                "seed": self.config.seed,
                "horizon": self.config.horizon,
                "policy_precision": self.config.policy_precision,
                "epistemic_weight": self.config.epistemic_weight,
                "pragmatic_weight": self.config.pragmatic_weight,
                "habit_prior_strength": self.config.habit_prior_strength,
                "action_temperature": self.config.action_temperature,
                "learning": self.config.learning,
                "learning_rate": self.config.learning_rate,
                "forget": self.config.forget,
                "max_policies": self.config.max_policies,
                "inference_iterations": self.config.inference_iterations,
                **({"phenotype_id": self.config.phenotype_id} if self.config.phenotype_id else {}),
            },
            "beliefs": [q.tolist() for q in self.beliefs],
            "last_action": self._last_action,
            "started": self._started,
            "t": self.t,
            "rng_state": self.rng.to_state(),
        }

    def save(self) -> str:
        return json.dumps(self.to_json())

    @classmethod
    def from_json(cls, payload: dict[str, Any] | str) -> "CategoricalAgent":
        if isinstance(payload, str):
            payload = json.loads(payload)
        model = model_from_dict(payload["model"])
        cfg = AgentConfig(**payload["config"])
        agent = cls(model, cfg)
        agent.beliefs = [as_f64(x) for x in payload["beliefs"]]
        agent._last_action = payload.get("last_action")
        agent._started = bool(payload.get("started", False))
        agent.t = int(payload.get("t", 0))
        agent.rng = Mulberry32.from_state(int(payload.get("rng_state", cfg.seed)))
        return agent
