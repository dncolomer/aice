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

__all__ = [
    "SCHEMA",
    "DEFAULT_MAX_POLICIES",
    "AgentConfig",
    "CategoricalAgent",
    "CategoricalModel",
    "ModelError",
    "StepResult",
    "dump_model",
    "enumerate_policies",
    "infer_states",
    "load_model",
    "model_from_dict",
    "model_to_dict",
    "orbital_model",
    "score_policies",
    "tmaze_model",
]
