from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class GenerativeWorldModel(nn.Module):
    """Learned discrete-latent generative model and amortized encoder.

    Generative parameters (trained, not hardcoded):
      p_theta(s_0)                 prior_logits
      p_theta(s_t | s_{t-1}, a_{t-1})  trans_logits[a, s, s']
      p_theta(o_t | s_t)           obs_logits[s, o]

    Recognition model:
      q_phi(s_t | o_t, s_{t-1}, a_{t-1})  MLP encoder over the same simplex
    """

    def __init__(
        self,
        n_observations: int,
        n_actions: int,
        latent_dim: int = 16,
        hidden_dim: int = 48,
    ) -> None:
        super().__init__()
        self.n_observations = n_observations
        self.n_actions = n_actions
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.prior_logits = nn.Parameter(torch.zeros(latent_dim))
        self.obs_logits = nn.Parameter(0.15 * torch.randn(latent_dim, n_observations))
        self.trans_logits = nn.Parameter(
            0.15 * torch.randn(n_actions, latent_dim, latent_dim)
        )
        self.encoder = _mlp(
            n_observations + latent_dim + n_actions, hidden_dim, latent_dim
        )

    def initial_prior(self, batch: int, device: torch.device | None = None) -> torch.Tensor:
        logits = self.prior_logits.unsqueeze(0).expand(batch, -1)
        if device is not None:
            logits = logits.to(device)
        return F.softmax(logits, dim=-1)

    def encode(
        self,
        observation: torch.Tensor,
        prev_state: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        return F.softmax(self.encode_logits(observation, prev_state, prev_action), dim=-1)

    def encode_logits(
        self,
        observation: torch.Tensor,
        prev_state: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        o = F.one_hot(observation.long(), self.n_observations).float()
        a = self._action_features(prev_action, o.shape[0], o.device)
        return self.encoder(torch.cat([o, prev_state, a], dim=-1))

    def decode_logits(self, state: torch.Tensor) -> torch.Tensor:
        return state @ self.obs_logits

    def decode_probs(self, state: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.decode_logits(state), dim=-1)

    def observation_log_probs(self) -> torch.Tensor:
        return F.log_softmax(self.obs_logits, dim=-1)

    def observation_probs_from_belief(self, belief: torch.Tensor) -> torch.Tensor:
        p_o_s = F.softmax(self.obs_logits, dim=-1)
        return belief @ p_o_s

    def transition_tensor(self) -> torch.Tensor:
        return F.softmax(self.trans_logits, dim=-1)

    def mix_transition(self, belief: torch.Tensor, action: int | torch.Tensor) -> torch.Tensor:
        """p(s'|belief, a) = sum_s p_theta(s'|s, a) belief(s)."""
        squeeze = False
        if belief.dim() == 1:
            belief = belief.unsqueeze(0)
            squeeze = True
        batch = belief.shape[0]
        device = belief.device
        trans = self.transition_tensor().to(device)
        if isinstance(action, int):
            action_t = torch.full((batch,), action, device=device, dtype=torch.long)
        else:
            action_t = action.long().view(-1).to(device)
            if action_t.numel() == 1 and batch > 1:
                action_t = action_t.expand(batch)
        action_t = torch.clamp(action_t, 0, self.n_actions - 1)
        ta = trans.index_select(0, action_t)
        nxt = torch.bmm(belief.unsqueeze(1), ta).squeeze(1)
        return nxt.squeeze(0) if squeeze else nxt

    def generative_posterior(
        self, prior: torch.Tensor, observation: torch.Tensor
    ) -> torch.Tensor:
        squeeze = False
        if prior.dim() == 1:
            prior = prior.unsqueeze(0)
            squeeze = True
        log_like = self.observation_log_probs().to(prior.device)
        obs = observation.long().view(-1)
        if obs.numel() == 1 and prior.shape[0] > 1:
            obs = obs.expand(prior.shape[0])
        ll = log_like.T.index_select(0, obs)
        log_post = torch.log(prior.clamp_min(1e-8)) + ll
        post = F.softmax(log_post, dim=-1)
        return post.squeeze(0) if squeeze else post

    def _action_features(
        self, action: torch.Tensor, batch: int, device: torch.device
    ) -> torch.Tensor:
        a = action.long().view(-1).to(device)
        if a.numel() == 1 and batch > 1:
            a = a.expand(batch)
        a = torch.where(a < 0, torch.zeros_like(a), a)
        a = torch.clamp(a, 0, self.n_actions - 1)
        return F.one_hot(a, self.n_actions).float()
