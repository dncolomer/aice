"""Numerics shared by categorical inference (float64, no torch)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

EPS = 1e-16


def as_f64(x: object) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def log_stable(x: np.ndarray | float) -> np.ndarray:
    return np.log(np.asarray(x, dtype=np.float64) + EPS)


def entropy(p: np.ndarray) -> float:
    q = np.clip(as_f64(p), EPS, None)
    return float(-(q * np.log(q)).sum())


def normalize_columns(x: np.ndarray) -> np.ndarray:
    """Normalise along axis 0 (categorical columns of A and B)."""
    y = as_f64(x)
    s = y.sum(axis=0, keepdims=True)
    if np.any(s <= 0):
        raise ValueError("cannot normalise: a column sums to 0")
    return y / s


def column_sums(x: np.ndarray) -> np.ndarray:
    return as_f64(x).sum(axis=0)


def factor_dot(tensor: np.ndarray, qs: Sequence[np.ndarray]) -> np.ndarray:
    """Contract trailing state axes of ``tensor`` with factor beliefs.

    ``tensor`` is (leading..., s0, s1, ...) with ``len(qs)`` state axes.
    """
    out = as_f64(tensor)
    n = len(qs)
    if out.ndim < n:
        raise ValueError(f"tensor ndim {out.ndim} < {n} state factors")
    for q in reversed(list(qs)):
        out = np.tensordot(out, as_f64(q), axes=([-1], [0]))
    return out


def contract_except(
    tensor: np.ndarray, qs: Sequence[np.ndarray], keep: int
) -> np.ndarray:
    """Contract every state axis except ``keep`` with the matching belief."""
    x = as_f64(tensor)
    n = x.ndim
    if n != len(qs):
        raise ValueError(f"expected {n} beliefs for tensor shape {x.shape}")
    letters = "abcdefghijklmnopqrstuvwxyz"
    tsub = letters[:n]
    parts = [tsub]
    ops: list[np.ndarray] = [x]
    for i, q in enumerate(qs):
        if i == keep:
            continue
        parts.append(letters[i])
        ops.append(as_f64(q))
    expr = ",".join(parts) + "->" + letters[keep]
    return np.einsum(expr, *ops)


def outer_product(vectors: Sequence[np.ndarray]) -> np.ndarray:
    out = as_f64(vectors[0])
    for v in vectors[1:]:
        out = np.multiply.outer(out, as_f64(v))
    return out


def wnorm(counts: np.ndarray) -> np.ndarray:
    """Dirichlet expected-log approximation used by SPM / pymdp ``spm_wnorm``.

    Returns ``1/sum - 1/a`` along axis 0 (negative of the usual 1/a - 1/sum).
    """
    a = as_f64(counts) + EPS
    tot = np.sum(a, axis=0, keepdims=True)
    return (1.0 / tot) - (1.0 / a)


class Mulberry32:
    """32-bit PRNG matching the TypeScript implementation (seeded, reproducible)."""

    def __init__(self, seed: int) -> None:
        self.state = int(seed) & 0xFFFFFFFF

    def random(self) -> float:
        # Matches js/src/math.ts Mulberry32 (Math.imul + unsigned >>>).
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ ((t + ((t ^ (t >> 7)) * (t | 61) & 0xFFFFFFFF)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return float((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def categorical(self, probs: np.ndarray) -> int:
        p = as_f64(probs)
        s = p.sum()
        if s <= 0:
            raise ValueError("cannot sample from a zero distribution")
        p = p / s
        u = self.random()
        acc = 0.0
        for i, pi in enumerate(p):
            acc += float(pi)
            if u <= acc:
                return int(i)
        return int(len(p) - 1)

    def to_state(self) -> int:
        return int(self.state)

    @classmethod
    def from_state(cls, state: int) -> "Mulberry32":
        rng = cls(0)
        rng.state = int(state) & 0xFFFFFFFF
        return rng
