"""Caller-supplied categorical generative model (JSON schema ``aice.categorical.v1``)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from aice.categorical.math import as_f64, column_sums, normalize_columns

SCHEMA = "aice.categorical.v1"
NORM_ATOL = 1e-5


class ModelError(ValueError):
    """Invalid generative-model shape or normalisation."""


@dataclass
class Factor:
    name: str
    n: int


@dataclass
class CategoricalModel:
    """Discrete POMDP tensors A, B, C, D, E (and optional Dirichlet counts)."""

    state_factors: list[Factor]
    observation_modalities: list[Factor]
    A: list[np.ndarray]
    B: list[np.ndarray]
    C: list[np.ndarray]
    D: list[np.ndarray]
    E: np.ndarray | None = None
    pA: list[np.ndarray] | None = None
    pB: list[np.ndarray] | None = None
    pD: list[np.ndarray] | None = None
    action_costs: np.ndarray | None = None
    names: dict[str, Any] = field(default_factory=dict)

    @property
    def n_factors(self) -> int:
        return len(self.state_factors)

    @property
    def n_modalities(self) -> int:
        return len(self.observation_modalities)

    @property
    def factor_sizes(self) -> list[int]:
        return [f.n for f in self.state_factors]

    @property
    def obs_sizes(self) -> list[int]:
        return [m.n for m in self.observation_modalities]

    @property
    def n_controls(self) -> list[int]:
        return [int(b.shape[-1]) for b in self.B]

    @property
    def n_actions(self) -> int:
        controlled = [n for n in self.n_controls if n > 1]
        if not controlled:
            return 1
        n = controlled[0]
        if any(c != n for c in controlled):
            raise ModelError(
                f"controlled factors must share one action dimension, got {self.n_controls}"
            )
        return n


def _factor_list(raw: Sequence[Any], kind: str) -> list[Factor]:
    out: list[Factor] = []
    if not raw:
        raise ModelError(f"{kind} must be a non-empty list")
    for i, item in enumerate(raw):
        if isinstance(item, dict):
            name = str(item.get("name", f"{kind}_{i}"))
            n = int(item["n"])
        else:
            name, n = f"{kind}_{i}", int(item)
        if n < 1:
            raise ModelError(f"{kind}[{i}] n must be >= 1, got {n}")
        out.append(Factor(name=name, n=n))
    return out


def _check_norm(arr: np.ndarray, label: str) -> None:
    s = column_sums(arr)
    if np.any(~np.isfinite(arr)):
        raise ModelError(f"{label} contains non-finite values")
    if np.any(arr < -1e-12):
        raise ModelError(f"{label} contains negative entries")
    if np.any(s <= 0):
        raise ModelError(f"{label} has a column that sums to 0")
    if np.max(np.abs(s - 1.0)) > NORM_ATOL:
        bad = float(np.max(np.abs(s - 1.0)))
        raise ModelError(
            f"{label} columns must sum to 1 (max |sum-1|={bad:.3e}, atol={NORM_ATOL})"
        )


def validate_model(model: CategoricalModel) -> CategoricalModel:
    sizes = model.factor_sizes
    if model.n_factors < 1:
        raise ModelError("need at least one hidden-state factor")
    if model.n_modalities < 1:
        raise ModelError("need at least one observation modality")
    if len(model.A) != model.n_modalities:
        raise ModelError(f"A has {len(model.A)} tensors, expected {model.n_modalities} modalities")
    if len(model.B) != model.n_factors:
        raise ModelError(f"B has {len(model.B)} tensors, expected {model.n_factors} factors")
    if len(model.C) != model.n_modalities:
        raise ModelError(f"C has {len(model.C)} vectors, expected {model.n_modalities} modalities")
    if len(model.D) != model.n_factors:
        raise ModelError(f"D has {len(model.D)} vectors, expected {model.n_factors} factors")

    for m, (mod, A_m) in enumerate(zip(model.observation_modalities, model.A)):
        expected = (mod.n, *sizes)
        if A_m.shape != expected:
            raise ModelError(
                f"A[{m}] ({mod.name}) has shape {A_m.shape}, expected {expected} "
                f"(n_obs, then each state factor)"
            )
        _check_norm(A_m, f"A[{m}] ({mod.name})")

    for f, (fac, B_f) in enumerate(zip(model.state_factors, model.B)):
        if B_f.ndim != 3 or B_f.shape[0] != fac.n or B_f.shape[1] != fac.n:
            raise ModelError(
                f"B[{f}] ({fac.name}) has shape {B_f.shape}, expected "
                f"({fac.n}, {fac.n}, n_controls) = (next, current, action)"
            )
        _check_norm(B_f, f"B[{f}] ({fac.name})")

    for m, (mod, C_m) in enumerate(zip(model.observation_modalities, model.C)):
        if C_m.shape != (mod.n,):
            raise ModelError(f"C[{m}] ({mod.name}) has shape {C_m.shape}, expected ({mod.n},)")

    for f, (fac, D_f) in enumerate(zip(model.state_factors, model.D)):
        if D_f.shape != (fac.n,):
            raise ModelError(f"D[{f}] ({fac.name}) has shape {D_f.shape}, expected ({fac.n},)")
        _check_norm(D_f.reshape(-1, 1), f"D[{f}] ({fac.name})")

    n_actions = model.n_actions
    if model.action_costs is not None and model.action_costs.shape != (n_actions,):
        raise ModelError(
            f"action_costs has shape {model.action_costs.shape}, expected ({n_actions},)"
        )
    if model.E is not None:
        e = model.E.reshape(-1)
        if e.size not in (n_actions,) and e.size < 1:
            raise ModelError("E must be a vector of action priors or policy priors")
        if np.any(e < -1e-12):
            raise ModelError("E contains negative entries")

    def _match_optional(opt: list[np.ndarray] | None, ref: list[np.ndarray], name: str) -> None:
        if opt is None:
            return
        if len(opt) != len(ref):
            raise ModelError(f"{name} length {len(opt)} != {len(ref)}")
        for i, (a, b) in enumerate(zip(opt, ref)):
            if a.shape != b.shape:
                raise ModelError(f"{name}[{i}] shape {a.shape} != {b.shape}")
            if np.any(a < 0):
                raise ModelError(f"{name}[{i}] contains negative Dirichlet counts")

    _match_optional(model.pA, model.A, "pA")
    _match_optional(model.pB, model.B, "pB")
    _match_optional(model.pD, model.D, "pD")
    return model


def model_from_dict(data: dict[str, Any]) -> CategoricalModel:
    schema = data.get("schema", SCHEMA)
    if schema != SCHEMA:
        raise ModelError(f"unsupported schema {schema!r}; expected {SCHEMA!r}")
    factors = _factor_list(data["state_factors"], "state_factors")
    mods = _factor_list(data["observation_modalities"], "observation_modalities")
    A = [as_f64(x) for x in data["A"]]
    B = [as_f64(x) for x in data["B"]]
    C = [as_f64(x).reshape(-1) for x in data["C"]]
    D = [as_f64(x).reshape(-1) for x in data["D"]]
    E = as_f64(data["E"]).reshape(-1) if data.get("E") is not None else None
    pA = [as_f64(x) for x in data["pA"]] if data.get("pA") is not None else None
    pB = [as_f64(x) for x in data["pB"]] if data.get("pB") is not None else None
    pD = [as_f64(x) for x in data["pD"]] if data.get("pD") is not None else None
    costs = as_f64(data["action_costs"]).reshape(-1) if data.get("action_costs") is not None else None
    model = CategoricalModel(
        state_factors=factors,
        observation_modalities=mods,
        A=A,
        B=B,
        C=C,
        D=D,
        E=E,
        pA=pA,
        pB=pB,
        pD=pD,
        action_costs=costs,
        names={"schema": SCHEMA},
    )
    return validate_model(model)


def model_to_dict(model: CategoricalModel) -> dict[str, Any]:
    def arrs(xs: Sequence[np.ndarray] | None) -> list[Any] | None:
        if xs is None:
            return None
        return [np.asarray(x, dtype=np.float64).tolist() for x in xs]

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "state_factors": [{"name": f.name, "n": f.n} for f in model.state_factors],
        "observation_modalities": [
            {"name": m.name, "n": m.n} for m in model.observation_modalities
        ],
        "A": arrs(model.A),
        "B": arrs(model.B),
        "C": arrs(model.C),
        "D": arrs(model.D),
    }
    if model.E is not None:
        payload["E"] = np.asarray(model.E, dtype=np.float64).tolist()
    if model.pA is not None:
        payload["pA"] = arrs(model.pA)
    if model.pB is not None:
        payload["pB"] = arrs(model.pB)
    if model.pD is not None:
        payload["pD"] = arrs(model.pD)
    if model.action_costs is not None:
        payload["action_costs"] = np.asarray(model.action_costs, dtype=np.float64).tolist()
    return payload


def load_model(source: str | Path | dict[str, Any]) -> CategoricalModel:
    if isinstance(source, dict):
        return model_from_dict(source)
    path = Path(source)
    return model_from_dict(json.loads(path.read_text()))


def dump_model(model: CategoricalModel, path: str | Path | None = None) -> str:
    text = json.dumps(model_to_dict(model), indent=2)
    if path is not None:
        Path(path).write_text(text + "\n")
    return text


def copy_model(model: CategoricalModel) -> CategoricalModel:
    return model_from_dict(model_to_dict(model))


def apply_dirichlet_params(model: CategoricalModel) -> CategoricalModel:
    """Set A, B, D from Dirichlet counts when those counts are present."""
    if model.pA is not None:
        model.A = [normalize_columns(p) for p in model.pA]
    if model.pB is not None:
        model.B = [normalize_columns(p) for p in model.pB]
    if model.pD is not None:
        model.D = [normalize_columns(p.reshape(-1, 1)).reshape(-1) for p in model.pD]
    return validate_model(model)
