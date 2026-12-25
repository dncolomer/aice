"""Variational state inference and expected free energy for categorical models."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from aice.categorical.math import (
    EPS,
    as_f64,
    contract_except,
    entropy,
    factor_dot,
    log_stable,
    outer_product,
    softmax,
    wnorm,
)
from aice.categorical.model import CategoricalModel, ModelError

DEFAULT_MAX_POLICIES = 256


def parse_observation(obs: int | Sequence[int], n_modalities: int) -> list[int]:
    if isinstance(obs, (int, np.integer)):
        if n_modalities != 1:
            raise ModelError(
                f"observation is a single index but the model has {n_modalities} modalities"
            )
        return [int(obs)]
    seq = [int(x) for x in obs]
    if len(seq) != n_modalities:
        raise ModelError(
            f"observation has {len(seq)} entries, expected {n_modalities} modalities"
        )
    return seq


def factor_action(n_controls: Sequence[int], action: int) -> list[int]:
    """Map a global action index onto each factor's control index."""
    out: list[int] = []
    for n_u in n_controls:
        if n_u <= 1:
            out.append(0)
        else:
            if action < 0 or action >= n_u:
                raise ModelError(f"action {action} is outside 0..{n_u - 1}")
            out.append(int(action))
    return out


def expected_states(
    qs: Sequence[np.ndarray], B: Sequence[np.ndarray], action: int
) -> list[np.ndarray]:
    u = factor_action([b.shape[-1] for b in B], action)
    nxt: list[np.ndarray] = []
    for q, b, uf in zip(qs, B, u):
        # B[s', s, u] @ q(s)
        nxt.append(as_f64(b[:, :, uf]) @ as_f64(q))
    return nxt


def expected_obs(
    qs: Sequence[np.ndarray], A: Sequence[np.ndarray]
) -> list[np.ndarray]:
    return [factor_dot(A_m, qs) for A_m in A]


def infer_states(
    model: CategoricalModel,
    observation: Sequence[int],
    prior: Sequence[np.ndarray],
    num_iter: int = 16,
) -> tuple[list[np.ndarray], float]:
    """Mean-field fixed-point iteration that minimises variational free energy.

    ``q(s_f) ∝ exp( E_{q_{≠f}}[log p(o|s)] + log p(s_f) )``

    Returns posterior marginals and the scalar VFE
    ``F = KL(q(s)||p(s)) - E_q[log p(o|s)]`` (mean-field).
    """
    obs = parse_observation(observation, model.n_modalities)
    for m, (o, n) in enumerate(zip(obs, model.obs_sizes)):
        if o < 0 or o >= n:
            raise ModelError(f"observation[{m}]={o} is outside 0..{n - 1}")

    log_like = np.zeros(tuple(model.factor_sizes), dtype=np.float64)
    for A_m, o in zip(model.A, obs):
        log_like += log_stable(A_m[o])

    qs = [as_f64(p).copy() for p in prior]
    ln_prior = [log_stable(p) for p in prior]
    n_iter = 1 if model.n_factors == 1 else max(1, int(num_iter))

    for _ in range(n_iter):
        for f in range(model.n_factors):
            msg = contract_except(log_like, qs, f)
            qs[f] = softmax(msg + ln_prior[f])

    fe = 0.0
    for f in range(model.n_factors):
        q = qs[f]
        fe += float(q @ (log_stable(q) - ln_prior[f]))
    fe -= float(factor_dot(log_like, qs))
    return qs, float(fe)


def state_info_gain(qs: Sequence[np.ndarray], A: Sequence[np.ndarray]) -> float:
    """I(s; o) = H[q(o)] - E_{q(s)}[H[p(o|s)]] summed over modalities."""
    ig = 0.0
    for A_m in A:
        qo = factor_dot(A_m, qs)
        h_qo = entropy(qo)
        # H[p(o|s)] for each state configuration, then average under q(s)
        p = np.clip(as_f64(A_m), EPS, None)
        h_A = -np.sum(p * np.log(p), axis=0)
        ig += h_qo - float(factor_dot(h_A, qs))
    return float(ig)


def expected_utility(qo: Sequence[np.ndarray], C: Sequence[np.ndarray]) -> float:
    """Pragmatic value: E_{q(o)}[C(o)] with C already in log-preference units."""
    return float(sum(as_f64(o) @ as_f64(c) for o, c in zip(qo, C)))


def param_info_gain_A(
    pA: Sequence[np.ndarray],
    qo: Sequence[np.ndarray],
    qs: Sequence[np.ndarray],
) -> float:
    """Novelty about A: ``- q(o) · (wnorm(pA) · q(s))`` with SPM-style wnorm."""
    ig = 0.0
    for pa, o in zip(pA, qo):
        wa = wnorm(pa) * (as_f64(pa) > 0)
        ig -= float(as_f64(o) @ factor_dot(wa, qs))
    return float(ig)


def param_info_gain_B(
    pB: Sequence[np.ndarray],
    qs_next: Sequence[np.ndarray],
    qs_prev: Sequence[np.ndarray],
    action: int,
) -> float:
    ig = 0.0
    u = factor_action([b.shape[-1] for b in pB], action)
    for pb, qn, qp, uf in zip(pB, qs_next, qs_prev, u):
        wb = wnorm(pb[:, :, uf]) * (as_f64(pb[:, :, uf]) > 0)
        # wb[s', s]; E_{q(s') q(s)}[wb]
        ig -= float(as_f64(qn) @ (wb @ as_f64(qp)))
    return float(ig)


@dataclass
class PolicyScore:
    actions: list[int]
    efe: float
    neg_efe: float
    pragmatic: float
    state_info_gain: float
    param_info_gain: float
    action_cost: float


def enumerate_policies(
    n_actions: int,
    horizon: int,
    max_policies: int = DEFAULT_MAX_POLICIES,
    seed: int = 0,
) -> tuple[list[list[int]], str]:
    """All length-``horizon`` action sequences, or a documented pruned subset.

    If ``n_actions ** horizon`` exceeds ``max_policies``, keep every one-step
    policy (the same action repeated) and fill the rest with a seeded sample of
    the remaining sequences. This is the cap that stops policy explosion.
    """
    horizon = max(1, int(horizon))
    n_actions = int(n_actions)
    max_policies = max(n_actions, int(max_policies))
    total = n_actions**horizon
    all_pols = [list(p) for p in itertools.product(range(n_actions), repeat=horizon)]
    if total <= max_policies:
        return all_pols, "full"
    kept: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for a in range(n_actions):
        pol = tuple([a] * horizon)
        kept.append(list(pol))
        seen.add(pol)
    rest = [p for p in all_pols if tuple(p) not in seen]
    # Seeded Fisher–Yates using Mulberry32 via local import to avoid cycles.
    from aice.categorical.math import Mulberry32

    rng = Mulberry32(seed ^ 0xA5A5A5A5)
    for i in range(len(rest) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        rest[i], rest[j] = rest[j], rest[i]
    for p in rest:
        if len(kept) >= max_policies:
            break
        kept.append(p)
    return kept, "pruned"


def score_policies(
    model: CategoricalModel,
    qs: Sequence[np.ndarray],
    horizon: int,
    max_policies: int,
    seed: int,
    learn_params: bool,
    available_actions: Sequence[int] | None,
) -> list[PolicyScore]:
    n_actions = model.n_actions
    policies, _ = enumerate_policies(n_actions, horizon, max_policies, seed)
    if available_actions is not None:
        allow = set(int(a) for a in available_actions)
        if not allow:
            raise ModelError("available_actions is empty")
        for a in allow:
            if a < 0 or a >= n_actions:
                raise ModelError(f"masked action {a} is outside 0..{n_actions - 1}")
        policies = [p for p in policies if p[0] in allow]
        if not policies:
            raise ModelError("no policies remain after action masking")

    costs = (
        as_f64(model.action_costs)
        if model.action_costs is not None
        else np.zeros(n_actions, dtype=np.float64)
    )
    scores: list[PolicyScore] = []
    for pol in policies:
        q = [as_f64(x).copy() for x in qs]
        prag = 0.0
        ig_s = 0.0
        ig_p = 0.0
        cost_acc = 0.0
        for a in pol:
            q_next = expected_states(q, model.B, a)
            qo = expected_obs(q_next, model.A)
            prag += expected_utility(qo, model.C)
            ig_s += state_info_gain(q_next, model.A)
            if learn_params:
                if model.pA is not None:
                    ig_p += param_info_gain_A(model.pA, qo, q_next)
                if model.pB is not None:
                    ig_p += param_info_gain_B(model.pB, q_next, q, a)
            cost_acc += float(costs[a])
            q = q_next
        prag_net = prag - cost_acc
        neg_efe = prag_net + ig_s + ig_p
        scores.append(
            PolicyScore(
                actions=list(pol),
                efe=float(-neg_efe),
                neg_efe=float(neg_efe),
                pragmatic=float(prag_net),
                state_info_gain=float(ig_s),
                param_info_gain=float(ig_p),
                action_cost=float(cost_acc),
            )
        )
    return scores


def policy_prior(model: CategoricalModel, policies: Sequence[Sequence[int]]) -> np.ndarray:
    n = len(policies)
    if model.E is None:
        return np.ones(n, dtype=np.float64) / n
    e = as_f64(model.E).reshape(-1)
    if e.size == n:
        p = np.clip(e, 0, None)
    elif e.size == model.n_actions:
        p = np.array([float(e[pol[0]]) for pol in policies], dtype=np.float64)
    else:
        raise ModelError(
            f"E has length {e.size}; expected {n} policies or {model.n_actions} actions"
        )
    s = p.sum()
    if s <= 0:
        return np.ones(n, dtype=np.float64) / n
    return p / s


def learn_dirichlet(
    model: CategoricalModel,
    observation: Sequence[int],
    qs: Sequence[np.ndarray],
    qs_prev: Sequence[np.ndarray] | None,
    action: int | None,
    lr: float,
    forget: float,
) -> None:
    """In-place Dirichlet update of pA, pB, pD and renormalise A, B, D."""
    lr = float(lr)
    forget = float(forget)
    if lr < 0:
        raise ModelError("learning_rate must be >= 0")
    if not 0 <= forget <= 1:
        raise ModelError("forget must be in [0, 1]")

    obs = parse_observation(observation, model.n_modalities)
    if model.pA is not None:
        for m, o in enumerate(obs):
            one = np.zeros(model.obs_sizes[m], dtype=np.float64)
            one[o] = 1.0
            delta = np.multiply.outer(one, outer_product(qs))
            if forget > 0:
                model.pA[m] = (1.0 - forget) * model.pA[m]
            model.pA[m] = model.pA[m] + lr * delta
        model.A = [p / p.sum(axis=0, keepdims=True) for p in model.pA]

    if model.pD is not None and qs_prev is None:
        for f, q in enumerate(qs):
            if forget > 0:
                model.pD[f] = (1.0 - forget) * model.pD[f]
            model.pD[f] = model.pD[f] + lr * as_f64(q)
            model.D[f] = model.pD[f] / model.pD[f].sum()

    if model.pB is not None and qs_prev is not None and action is not None:
        u = factor_action(model.n_controls, action)
        for f, uf in enumerate(u):
            # B[s', s, u] += lr * q_next(s') outer q_prev(s)
            delta = np.outer(as_f64(qs[f]), as_f64(qs_prev[f]))
            if forget > 0:
                model.pB[f][:, :, uf] = (1.0 - forget) * model.pB[f][:, :, uf]
            model.pB[f][:, :, uf] = model.pB[f][:, :, uf] + lr * delta
        model.B = [p / p.sum(axis=0, keepdims=True) for p in model.pB]
