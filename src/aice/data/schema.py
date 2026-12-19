"""Typed JSONL trajectory schema for AICE synthetic and gameplay data.

This is the contract used by synthetic generators, the Grok hook, replay
training, and the Observatory-K ingestion plan. Keep field names stable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SCHEMA_VERSION = "aice.trajectory.v1"


@dataclass
class TrajectoryStep:
    t: int
    observation: int
    action: int | None
    reward: float
    done: bool
    belief_entropy: float | None = None
    selected_policy: str | None = None
    dt_ms: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryStep":
        extra = dict(data.get("extra") or {})
        return cls(
            t=int(data["t"]),
            observation=int(data["observation"]),
            action=None if data.get("action") is None else int(data["action"]),
            reward=float(data.get("reward", 0.0)),
            done=bool(data.get("done", False)),
            belief_entropy=(
                None
                if data.get("belief_entropy") is None
                else float(data["belief_entropy"])
            ),
            selected_policy=data.get("selected_policy"),
            dt_ms=None if data.get("dt_ms") is None else float(data["dt_ms"]),
            extra=extra,
        )


@dataclass
class TrajectoryRecord:
    """One episode in AICE JSONL files (one JSON object per line)."""

    schema_version: str
    env_name: str
    episode_id: str
    seed: int
    source: str
    steps: list[TrajectoryStep]
    success: bool
    return_sum: float
    hidden_context: int | None = None
    agent_id: str | None = None
    notes: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload

    def to_json_line(self) -> str:
        import json

        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryRecord":
        steps = [TrajectoryStep.from_dict(s) for s in data.get("steps", [])]
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            env_name=str(data["env_name"]),
            episode_id=str(data["episode_id"]),
            seed=int(data.get("seed", 0)),
            source=str(data.get("source", "unknown")),
            steps=steps,
            success=bool(data.get("success", False)),
            return_sum=float(data.get("return_sum", 0.0)),
            hidden_context=(
                None
                if data.get("hidden_context") is None
                else int(data["hidden_context"])
            ),
            agent_id=data.get("agent_id"),
            notes=data.get("notes"),
            metadata=dict(data.get("metadata") or {}),
        )

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {self.schema_version!r}; "
                f"expected {SCHEMA_VERSION!r}"
            )
        if not self.env_name:
            raise ValueError("env_name is required")
        if not self.episode_id:
            raise ValueError("episode_id is required")
        if not self.steps:
            raise ValueError("steps must be non-empty")
        for i, step in enumerate(self.steps):
            if step.t != i:
                raise ValueError(f"step index mismatch at t={step.t}, expected {i}")
            if step.observation < 0:
                raise ValueError("observation must be a non-negative index")
            if step.action is not None and step.action < 0:
                raise ValueError("action must be a non-negative index when set")


def schema_json() -> dict[str, Any]:
    """JSON Schema-like description for docs and validators."""
    return {
        "title": "AICETrajectoryRecord",
        "schema_version": SCHEMA_VERSION,
        "type": "object",
        "required": [
            "schema_version",
            "env_name",
            "episode_id",
            "seed",
            "source",
            "steps",
            "success",
            "return_sum",
        ],
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "env_name": {"type": "string"},
            "episode_id": {"type": "string"},
            "seed": {"type": "integer"},
            "source": {
                "type": "string",
                "description": (
                    "Origin of the trajectory, e.g. synthetic:tmaze, "
                    "grok, observatory-k."
                ),
            },
            "success": {"type": "boolean"},
            "return_sum": {"type": "number"},
            "hidden_context": {
                "type": ["integer", "null"],
                "description": "Ground-truth hidden state for synthetic eval only.",
            },
            "agent_id": {
                "type": ["string", "null"],
                "description": "Anonymous agent or player identifier.",
            },
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["t", "observation", "reward", "done"],
                    "properties": {
                        "t": {"type": "integer"},
                        "observation": {"type": "integer"},
                        "action": {"type": ["integer", "null"]},
                        "reward": {"type": "number"},
                        "done": {"type": "boolean"},
                        "belief_entropy": {"type": ["number", "null"]},
                        "selected_policy": {"type": ["string", "null"]},
                        "dt_ms": {
                            "type": ["number", "null"],
                            "description": "Wall-clock step latency in milliseconds.",
                        },
                    },
                },
            },
        },
    }
