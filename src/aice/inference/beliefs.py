from __future__ import annotations

import numpy as np
import torch

from aice.models.world_model import GenerativeWorldModel


def entropy(probs: torch.Tensor) -> torch.Tensor:
    p = probs.clamp_min(1e-8)
    return -(p * p.log()).sum(dim=-1)


class BeliefState:
    """Online variational beliefs over latent states."""

    def __init__(self, model: GenerativeWorldModel, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.probs = model.initial_prior(1, device).squeeze(0).detach()
        self.prev_action = torch.zeros((), dtype=torch.long, device=device)
        self._initialized = False

    def reset(self) -> None:
        self.probs = self.model.initial_prior(1, self.device).squeeze(0).detach()
        self.prev_action = torch.zeros((), dtype=torch.long, device=self.device)
        self._initialized = False

    def update(self, observation: int, action_taken: int | None = None) -> torch.Tensor:
        """Incorporate a new observation, optionally after an action.

        Online filtering uses the learned generative model: the action
        conditioned transition prior and Bayes posterior from p_theta(o|s).
        The amortized encoder is used during VFE training.
        """
        obs = torch.tensor([observation], device=self.device, dtype=torch.long)
        if self._initialized and action_taken is not None:
            prior = self.model.mix_transition(self.probs.unsqueeze(0), int(action_taken))
        else:
            prior = self.model.initial_prior(1, self.device)

        q_gen = self.model.generative_posterior(prior, obs)
        self.probs = q_gen.squeeze(0).detach()
        if action_taken is not None:
            self.prev_action = torch.tensor(action_taken, device=self.device)
        self._initialized = True
        return self.probs

    def numpy(self) -> np.ndarray:
        return self.probs.detach().cpu().numpy()

    def entropy(self) -> float:
        return float(entropy(self.probs).item())
