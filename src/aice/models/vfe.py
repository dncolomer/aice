from __future__ import annotations

import torch

from aice.models.world_model import GenerativeWorldModel


def categorical_kl(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    q = q.clamp_min(1e-8)
    p = p.clamp_min(1e-8)
    return (q * (q.log() - p.log())).sum(dim=-1)


def expected_nll(belief: torch.Tensor, obs_log_probs: torch.Tensor) -> torch.Tensor:
    """E_q[-log p(o|s)] with obs_log_probs indexed at the true observation."""
    return -(belief * obs_log_probs).sum(dim=-1)


def vfe_loss(
    model: GenerativeWorldModel,
    observations: torch.Tensor,
    actions: torch.Tensor,
    mask: torch.Tensor,
    kl_beta: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Sequence variational free energy.

    F = E_q[-log p_theta(o_t | s_t)] + beta * KL(q_phi(s_t | ...) || p_theta(s_t | ...))
    """
    batch, t_max = observations.shape
    device = observations.device
    prev_state = model.initial_prior(batch, device)
    prev_action = torch.zeros(batch, dtype=torch.long, device=device)
    recon_acc = observations.new_zeros(())
    kl_acc = observations.new_zeros(())
    steps = mask.sum().clamp_min(1.0)

    for t in range(t_max):
        obs_t = observations[:, t]
        q = model.encode(obs_t, prev_state, prev_action)
        if t == 0:
            prior = model.initial_prior(batch, device)
        else:
            prior = model.mix_transition(prev_state, prev_action)

        log_po = model.observation_log_probs().to(device)
        log_po_obs = log_po.T.index_select(0, obs_t.long())
        nll = expected_nll(q, log_po_obs)
        kl = categorical_kl(q, prior)
        step_mask = mask[:, t]
        recon_acc = recon_acc + (nll * step_mask).sum()
        kl_acc = kl_acc + (kl * step_mask).sum()

        prev_state = q
        prev_action = actions[:, t]

    recon = recon_acc / steps
    kl = kl_acc / steps
    free_energy = recon + kl_beta * kl
    return {
        "free_energy": free_energy,
        "reconstruction": recon,
        "kl": kl,
    }
