import json
from pathlib import Path

import pytest

from aice.synthetic.grok_generator import GrokSyntheticGenerator, XAI_CHAT_URL


def test_offline_fallback_without_api_key(tmp_path: Path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    gen = GrokSyntheticGenerator()
    assert gen.online is False
    out = tmp_path / "offline.jsonl"
    recs = gen.generate(env_name="tmaze", n=3, seed=2, out_path=out)
    assert len(recs) == 3
    assert all(r.source.startswith("grok-offline") for r in recs)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 3
    parsed = json.loads(lines[0])
    assert parsed["schema_version"] == recs[0].schema_version


def test_api_url_is_xai_v1():
    assert XAI_CHAT_URL == "https://api.x.ai/v1/chat/completions"
