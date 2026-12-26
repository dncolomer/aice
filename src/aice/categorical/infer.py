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


def require_int(value: object, name: str) -> int:
    """Reject anything that is not an integer index (no float truncation)."""
    if isinstance(value, (bool, np.bool_)):
        raise ModelError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise ModelError(f"{name} must be an integer, got {value!r}")


def parse_observation(obs: int | Sequence[int], n_modalities: int) -> list[int]:
    if isinstance(obs, (int, np.integer)) and not isinstance(obs, (bool, np.bool_)):
        if n_modalities != 1:
            raise ModelError(
                f"observation is a single index but the model has {n_modalities} modalities"
            )
        return [int(obs)]
    if isinstance(obs, (str, bytes)) or not isinstance(obs, Sequence):
        raise ModelError(f"observation must be an integer, got {obs!r}")
    seq = [require_int(x, f"observation[{i}]") for i, x in enumerate(obs)]
    if len(seq) != n_modalities:
        raise ModelError(
            f"observation has {len(seq)} entries, expected {n_modalities} modalities"
        )
    return seq


def factor_action(n_controls: Sequence[int], action: int) -> list[int]:
    """Map a global action index onto each factor's control index."""
    action = require_int(action, "action")
    out: list[int] = []
    for n_u in n_controls:
        if n_u <= 1:
            out.append(0)
        else:
            if action < 0 or action >= n_u:
                raise ModelError(f"action {action} is outside 0..{n_u - 1}")
            out.append(action)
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


def _power_exceeds(base: int, exp: int, cap: int) -> bool:
    """True if ``base ** exp > cap``, without computing a huge integer."""
    if cap < 0:
        return True
    if exp <= 0:
        return 1 > cap
    n = 1
    for _ in range(exp):
        n *= base
        if n > cap:
            return True
    return False


def _sample_unique_suffixes(
    n_actions: int,
    suffix_len: int,
    k: int,
    rng: object,
    reserved: tuple[int, ...] | None,
) -> list[list[int]]:
    """``k`` distinct suffixes; never lists the full ``n_actions ** suffix_len`` set."""
    if k <= 0:
        return []
    if suffix_len <= 0:
        return [[]]
    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    if reserved is not None and len(reserved) == suffix_len:
        seen.add(reserved)
        out.append(list(reserved))
    while len(out) < k:
        seq = tuple(int(rng.random() * n_actions) for _ in range(suffix_len))  # type: ignore[union-attr]
        if seq in seen:
            continue
        seen.add(seq)
        out.append(list(seq))
    return out


def enumerate_policies(
    n_actions: int,
    horizon: int,
    max_policies: int = DEFAULT_MAX_POLICIES,
    seed: int = 0,
    available_actions: Sequence[int] | None = None,
) -> tuple[list[list[int]], str]:
    """Action sequences of length ``horizon``, pruned without listing ``n^H`` policies.

    If the full set fits in ``max_policies``, every sequence is kept (``full``).
    Otherwise the kept set is **balanced across first actions** (after masking):
    each allowed first action gets the same number of continuations (plus at most
    one leftover), always including the repeated-action policy for that first
    action. First-action probabilities are then the unweighted marginal of
    ``q(π)`` over that balanced set — no extra sampling-weight correction.
    """
    horizon = max(1, int(horizon))
    n_actions = int(n_actions)
    if n_actions < 1:
        raise ModelError("n_actions must be >= 1")
    if available_actions is None:
        first = list(range(n_actions))
    else:
        first = sorted({require_int(a, "available_actions") for a in available_actions})
        if not first:
            raise ModelError("available_actions is empty")
        for a in first:
            if a < 0 or a >= n_actions:
                raise ModelError(f"masked action {a} is outside 0..{n_actions - 1}")
    n_first = len(first)
    max_policies = max(n_first, int(max_policies))
    suffix_len = horizon - 1
    if suffix_len == 0:
        return [[a] for a in first], "full"
    # Full set fits iff n_first * n^{H-1} <= max_policies.
    per_action_cap = max_policies // n_first
    if not _power_exceeds(n_actions, suffix_len, per_action_cap):
        suffix_count = n_actions**suffix_len
        if n_first * suffix_count <= max_policies:
            return [
                [a0, *suf]
                for a0 in first
                for suf in itertools.product(range(n_actions), repeat=suffix_len)
            ], "full"

    from aice.categorical.math import Mulberry32

    rng = Mulberry32(seed ^ 0xA5A5A5A5)
    # Equal quota per first action so the unweighted q(π) marginal stays
    # unbiased when every kept policy scores the same. Remainder slots unused.
    quota = max(1, max_policies // n_first)
    kept: list[list[int]] = []
    for a0 in first:
        reserved = tuple([a0] * suffix_len)
        suffixes = _sample_unique_suffixes(n_actions, suffix_len, quota, rng, reserved)
        for suf in suffixes:
            kept.append([a0, *suf])
    return kept, "pruned"


def score_policies(
    model: CategoricalModel,
    qs: Sequence[np.ndarray],
    horizon: int,
    max_policies: int,
    seed: int,
    learn_params: bool,
    available_actions: Sequence[int] | None,
    epistemic_weight: float = 1.0,
    pragmatic_weight: float = 1.0,
) -> list[PolicyScore]:
    n_actions = model.n_actions
    policies, _ = enumerate_policies(
        n_actions, horizon, max_policies, seed, available_actions
    )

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
        neg_efe = pragmatic_weight * prag_net + epistemic_weight * (ig_s + ig_p)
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
