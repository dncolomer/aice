from __future__ import annotations

import numpy as np
import torch

from aice.inference.beliefs import entropy
from aice.models.world_model import GenerativeWorldModel


class ExpectedFreeEnergyPlanner:
    """Evaluate actions with Expected Free Energy and observation branching.

    G(a) = E_{p(o|a)}[ -w_e * IG(o) - w_p * C(o) + G*(s'|o) ]

    IG is latent entropy reduction after an imagined observation. Nested
    G* is the best continuation under the posterior, so a cue-seeking
    first action can be followed by a context-specific pragmatic action.
    Lower G is better.
    """

    def __init__(
        self,
        model: GenerativeWorldModel,
        preference_logits: np.ndarray,
        n_actions: int,
        horizon: int = 2,
        epistemic_weight: float = 1.0,
        pragmatic_weight: float = 1.0,
        max_branching: int = 4,
        terminal_observations: tuple[int, ...] = (),
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.n_actions = n_actions
        self.horizon = horizon
        self.epistemic_weight = epistemic_weight
        self.pragmatic_weight = pragmatic_weight
        self.max_branching = max_branching
        self.terminal_observations = set(terminal_observations)
        self.device = device or next(model.parameters()).device
        # Linear utilities C(o). Using log-softmax here would punish every
        # non-reward observation, including informative cues, and then a
        # two-step diagnose-then-act policy can lose to a one-step gamble.
        self.util = torch.as_tensor(
            preference_logits, device=self.device, dtype=torch.float32
        )

    def select(self, belief: torch.Tensor) -> tuple[int, dict]:
        q = belief.detach()
        if q.dim() == 2:
            q = q.squeeze(0)
        with torch.no_grad():
            g_values = []
            epi_values = []
            prag_values = []
            n_act = min(self.n_actions, self.max_branching)
            for action in range(n_act):
                g, epi, prag = self._action_g(q, action, self.horizon)
                g_values.append(g)
                epi_values.append(epi)
                prag_values.append(prag)
            best = int(np.argmin(g_values))
        return best, {
            "g": float(g_values[best]),
            "sequence": [best],
            "epistemic": float(epi_values[best]),
            "pragmatic": float(prag_values[best]),
            "n_candidates": n_act,
            "g_by_action": [float(x) for x in g_values],
        }

    def evaluate_sequence(
        self, belief: torch.Tensor, actions: tuple[int, ...] | list[int]
    ) -> tuple[float, dict]:
        q = belief.detach()
        if q.dim() == 2:
            q = q.squeeze(0)
        total = 0.0
        epi_sum = 0.0
        prag_sum = 0.0
        depth = len(actions)
        for action in actions:
            g, epi, prag = self._action_g(q, int(action), max(depth, 1), recurse=False)
            total += g
            epi_sum += epi
            prag_sum += prag
            q = self.model.mix_transition(q, int(action))
            if q.dim() == 2:
                q = q.squeeze(0)
            depth -= 1
        return float(total), {"epistemic": float(epi_sum), "pragmatic": float(prag_sum)}

    def _action_g(
        self,
        belief: torch.Tensor,
        action: int,
        depth: int,
        recurse: bool = True,
    ) -> tuple[float, float, float]:
        prior = self.model.mix_transition(belief, action)
        if prior.dim() == 2:
            prior = prior.squeeze(0)
        p_o = self.model.observation_probs_from_belief(prior.unsqueeze(0)).squeeze(0)
        p_o = p_o.clamp_min(1e-8)
        h_prior = entropy(prior)
        log_po_s = self.model.observation_log_probs().to(self.device)
        log_prior = torch.log(prior.clamp_min(1e-8))

        g = 0.0
        ig_acc = 0.0
        prag_acc = 0.0
        n_obs = self.model.n_observations
        n_act = min(self.n_actions, self.max_branching)
        for o in range(n_obs):
            po = float(p_o[o].item())
            log_post = log_prior + log_po_s[:, o]
            post = torch.softmax(log_post, dim=-1)
            ig = float((h_prior - entropy(post)).item())
            prag = float(self.util[o].item())
            future = 0.0
            if (
                recurse
                and depth > 1
                and o not in self.terminal_observations
            ):
                child = [
                    self._action_g(post, a2, depth - 1)[0] for a2 in range(n_act)
                ]
                future = min(child)
            g += po * (
                -self.epistemic_weight * ig - self.pragmatic_weight * prag + future
            )
            ig_acc += po * ig
            prag_acc += po * prag
        return g, ig_acc, prag_acc
