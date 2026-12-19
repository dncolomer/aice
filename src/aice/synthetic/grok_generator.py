"""Optional Grok (xAI) synthetic POMDP scenario and trajectory generator.

When ``XAI_API_KEY`` is set, requests structured JSON from
``https://api.x.ai/v1/chat/completions``. When the key is missing, a
deterministic offline generator is used so tests and training stay fully
reproducible without network access.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from aice.data.schema import SCHEMA_VERSION, TrajectoryRecord, TrajectoryStep
from aice.synthetic.generate import generate_synthetic

XAI_CHAT_URL = "https://api.x.ai/v1/chat/completions"
DEFAULT_MODEL = "grok-3"


SYSTEM_PROMPT = """You generate synthetic partially observable diagnostic POMDP
scenarios for the AICE engine. Return a JSON object with keys:
env_name (tmaze or orbital), n_episodes (int), notes (string),
and episodes: a list of objects with episode_id, hidden_context (int),
success (bool), steps: [{t, observation, action, reward, done}].
Keep observations and actions as non-negative integers. Do not include
spoilers about Observatory-K or any commercial game content. Invent only
synthetic diagnostic rollouts."""


class GrokSyntheticGenerator:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("XAI_API_KEY")
        self.model = model or os.environ.get("XAI_MODEL", DEFAULT_MODEL)
        self.timeout_s = timeout_s

    @property
    def online(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        env_name: str = "tmaze",
        n: int = 8,
        seed: int = 0,
        out_path: str | Path | None = None,
    ) -> list[TrajectoryRecord]:
        if self.online:
            try:
                records = self._generate_online(env_name=env_name, n=n, seed=seed)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
                records = self._generate_offline(env_name=env_name, n=n, seed=seed)
        else:
            records = self._generate_offline(env_name=env_name, n=n, seed=seed)
        if out_path is not None:
            path = Path(out_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(rec.to_json_line() + "\n")
        return records

    def _generate_offline(
        self, env_name: str, n: int, seed: int
    ) -> list[TrajectoryRecord]:
        records = generate_synthetic(env_name=env_name, n=n, seed=seed, policy="random")
        for rec in records:
            rec.source = f"grok-offline:{env_name}"
            rec.notes = "deterministic offline fallback (XAI_API_KEY not used)"
        return records

    def _generate_online(
        self, env_name: str, n: int, seed: int
    ) -> list[TrajectoryRecord]:
        user = (
            f"Generate {n} synthetic {env_name} diagnostic episodes with seed {seed}. "
            "Prefer cue-seeking then pragmatic repair/reward."
        )
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            XAI_CHAT_URL,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        content = raw["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return self._records_from_payload(parsed, env_name=env_name, seed=seed)

    def _records_from_payload(
        self, parsed: dict[str, Any], env_name: str, seed: int
    ) -> list[TrajectoryRecord]:
        episodes = parsed.get("episodes") or []
        records: list[TrajectoryRecord] = []
        for i, ep in enumerate(episodes):
            steps = [
                TrajectoryStep.from_dict(s) if isinstance(s, dict) else s
                for s in ep.get("steps", [])
            ]
            rec = TrajectoryRecord(
                schema_version=SCHEMA_VERSION,
                env_name=str(ep.get("env_name", env_name)),
                episode_id=str(ep.get("episode_id", f"grok-{env_name}-{i:05d}")),
                seed=int(ep.get("seed", seed + i)),
                source="grok",
                steps=steps,
                success=bool(ep.get("success", False)),
                return_sum=float(
                    ep.get("return_sum", sum(s.reward for s in steps))
                ),
                hidden_context=(
                    None
                    if ep.get("hidden_context") is None
                    else int(ep["hidden_context"])
                ),
                notes=parsed.get("notes"),
                metadata={"model": self.model},
            )
            rec.validate()
            records.append(rec)
        if not records:
            raise ValueError("Grok response contained no episodes")
        return records
