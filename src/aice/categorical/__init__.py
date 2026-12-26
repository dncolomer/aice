"""Caller-supplied discrete-state active inference (numpy, no torch)."""

from aice.categorical.agent import AgentConfig, CategoricalAgent, StepResult
from aice.categorical.examples import orbital_model, tmaze_model
from aice.categorical.infer import (
    DEFAULT_MAX_POLICIES,
    enumerate_policies,
    infer_states,
    score_policies,
)
from aice.categorical.model import (
    SCHEMA,
    CategoricalModel,
    ModelError,
    dump_model,
    load_model,
    model_from_dict,
    model_to_dict,
)
from aice.categorical.phenotype import (
    COMPUTATIONAL_PHENOTYPES,
    COMPUTATIONAL_PHENOTYPE_IDS,
    ComputationalPhenotype,
    create_phenotype,
    get_phenotype,
    list_phenotypes,
    phenotype_to_agent_kwargs,
    resolve_phenotype,
    validate_phenotype,
)

__all__ = [
    "SCHEMA",
    "DEFAULT_MAX_POLICIES",
    "COMPUTATIONAL_PHENOTYPES",
    "COMPUTATIONAL_PHENOTYPE_IDS",
    "AgentConfig",
    "CategoricalAgent",
    "CategoricalModel",
    "ComputationalPhenotype",
    "ModelError",
    "StepResult",
    "create_phenotype",
    "dump_model",
    "enumerate_policies",
    "get_phenotype",
    "infer_states",
    "list_phenotypes",
    "load_model",
    "model_from_dict",
    "model_to_dict",
    "orbital_model",
    "phenotype_to_agent_kwargs",
    "resolve_phenotype",
    "score_policies",
    "tmaze_model",
    "validate_phenotype",
]
