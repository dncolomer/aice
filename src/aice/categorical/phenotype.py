"""Generic Active Inference / Free Energy Principle computational phenotypes.

Grounded in computational phenotyping under active inference:
- Schwartenbeck & Friston (2016), Computational phenotyping in psychiatry
- Friston et al. (2016), Active inference and learning
- Friston et al. (2021), Sophisticated inference
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from aice.categorical.model import ModelError


@dataclass(frozen=True)
class ComputationalPhenotype:
    """Parameterisation of an active-inference agent's policy selection regime."""

    id: str
    name: str
    description: str
    horizon: int
    policy_precision: float
    epistemic_weight: float
    pragmatic_weight: float
    habit_prior_strength: float
    action_temperature: float
    inference_iterations: int = 16


def _check_finite_nonneg(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ModelError(f"{name} must be a finite number >= 0, got {value!r}")


def validate_phenotype(p: ComputationalPhenotype) -> ComputationalPhenotype:
    if not isinstance(p.id, str) or not p.id.strip():
        raise ModelError("phenotype id must be a non-empty string")
    if isinstance(p.horizon, bool) or not isinstance(p.horizon, int) or p.horizon < 1:
        raise ModelError(f"horizon must be an integer >= 1, got {p.horizon!r}")
    if (
        isinstance(p.policy_precision, bool)
        or not isinstance(p.policy_precision, (int, float))
        or not math.isfinite(p.policy_precision)
        or p.policy_precision <= 0
    ):
        raise ModelError(f"policy_precision must be a finite number > 0, got {p.policy_precision!r}")
    _check_finite_nonneg(p.epistemic_weight, "epistemic_weight")
    _check_finite_nonneg(p.pragmatic_weight, "pragmatic_weight")
    _check_finite_nonneg(p.habit_prior_strength, "habit_prior_strength")
    _check_finite_nonneg(p.action_temperature, "action_temperature")
    if (
        isinstance(p.inference_iterations, bool)
        or not isinstance(p.inference_iterations, int)
        or p.inference_iterations < 1
    ):
        raise ModelError(
            f"inference_iterations must be an integer >= 1, got {p.inference_iterations!r}"
        )
    return p


def create_phenotype(
    *,
    id: str,
    horizon: int,
    policy_precision: float,
    epistemic_weight: float,
    pragmatic_weight: float,
    habit_prior_strength: float,
    action_temperature: float,
    name: str | None = None,
    description: str = "",
    inference_iterations: int = 16,
) -> ComputationalPhenotype:
    clean_id = id.strip() if isinstance(id, str) else id
    p = ComputationalPhenotype(
        id=clean_id,
        name=(name.strip() if name else clean_id),
        description=description.strip(),
        horizon=horizon,
        policy_precision=float(policy_precision),
        epistemic_weight=float(epistemic_weight),
        pragmatic_weight=float(pragmatic_weight),
        habit_prior_strength=float(habit_prior_strength),
        action_temperature=float(action_temperature),
        inference_iterations=inference_iterations,
    )
    return validate_phenotype(p)


COMPUTATIONAL_PHENOTYPES: Mapping[str, ComputationalPhenotype] = {
    "deliberative_planner": create_phenotype(
        id="deliberative_planner",
        name="Deliberative Planner",
        description=(
            "Deep multi-step planning horizon with balanced epistemic and pragmatic "
            "value, high policy precision, and restrained habit influence."
        ),
        horizon=3,
        policy_precision=16.0,
        epistemic_weight=1.0,
        pragmatic_weight=1.0,
        habit_prior_strength=0.5,
        action_temperature=0.15,
        inference_iterations=16,
    ),
    "epistemic_explorer": create_phenotype(
        id="epistemic_explorer",
        name="Epistemic Explorer",
        description=(
            "High epistemic weight favoring uncertainty reduction and "
            "information-seeking policies over immediate utility."
        ),
        horizon=2,
        policy_precision=8.0,
        epistemic_weight=2.2,
        pragmatic_weight=0.65,
        habit_prior_strength=0.2,
        action_temperature=0.45,
        inference_iterations=16,
    ),
    "habitual_executor": create_phenotype(
        id="habitual_executor",
        name="Habitual Executor",
        description=(
            "Strong habit prior E(pi) with shallow deliberation and low epistemic "
            "drive, favoring familiar action sequences."
        ),
        horizon=1,
        policy_precision=6.0,
        epistemic_weight=0.25,
        pragmatic_weight=0.85,
        habit_prior_strength=2.5,
        action_temperature=0.15,
        inference_iterations=8,
    ),
    "myopic_pragmatist": create_phenotype(
        id="myopic_pragmatist",
        name="Myopic Pragmatist",
        description=(
            "Short planning horizon dominated by immediate pragmatic utility with "
            "minimal epistemic weight."
        ),
        horizon=1,
        policy_precision=12.0,
        epistemic_weight=0.15,
        pragmatic_weight=2.0,
        habit_prior_strength=0.4,
        action_temperature=0.2,
        inference_iterations=12,
    ),
    "imprecise_agent": create_phenotype(
        id="imprecise_agent",
        name="Imprecise Agent",
        description=(
            "Low policy precision gamma and high action temperature yielding "
            "diffuse policy posteriors and high-variance behavior."
        ),
        horizon=2,
        policy_precision=1.2,
        epistemic_weight=0.7,
        pragmatic_weight=0.7,
        habit_prior_strength=0.3,
        action_temperature=1.1,
        inference_iterations=8,
    ),
}

COMPUTATIONAL_PHENOTYPE_IDS: tuple[str, ...] = (
    "deliberative_planner",
    "epistemic_explorer",
    "habitual_executor",
    "myopic_pragmatist",
    "imprecise_agent",
)


def get_phenotype(phenotype_id: str) -> ComputationalPhenotype:
    if phenotype_id not in COMPUTATIONAL_PHENOTYPES:
        raise ModelError(
            f"unknown computational phenotype {phenotype_id!r}; "
            f"expected one of {', '.join(COMPUTATIONAL_PHENOTYPE_IDS)}"
        )
    return COMPUTATIONAL_PHENOTYPES[phenotype_id]


def list_phenotypes() -> list[ComputationalPhenotype]:
    return [COMPUTATIONAL_PHENOTYPES[pid] for pid in COMPUTATIONAL_PHENOTYPE_IDS]


def resolve_phenotype(spec: ComputationalPhenotype | str) -> ComputationalPhenotype:
    if isinstance(spec, str):
        return get_phenotype(spec)
    return validate_phenotype(spec)


def phenotype_to_agent_kwargs(
    phenotype: ComputationalPhenotype | str,
    **overrides: Any,
) -> dict[str, Any]:
    p = resolve_phenotype(phenotype)
    out: dict[str, Any] = {
        "horizon": p.horizon,
        "policy_precision": p.policy_precision,
        "epistemic_weight": p.epistemic_weight,
        "pragmatic_weight": p.pragmatic_weight,
        "habit_prior_strength": p.habit_prior_strength,
        "action_temperature": p.action_temperature,
        "inference_iterations": p.inference_iterations,
        "phenotype_id": p.id,
    }
    out.update(overrides)
    return out
