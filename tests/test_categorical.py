import json
import math

import numpy as np
import pytest

from aice.categorical import (
    CategoricalAgent,
    ModelError,
    load_model,
    model_to_dict,
    orbital_model,
    tmaze_model,
)
from aice.categorical.infer import enumerate_policies, infer_states, score_policies
from aice.categorical.math import Mulberry32


def test_tmaze_model_validates():
    m = tmaze_model()
    assert m.n_actions == 4
    assert m.n_factors == 2
    assert m.A[0].shape == (5, 2, 4)


def test_invalid_A_shape():
    data = model_to_dict(tmaze_model())
    data["A"][0] = np.ones((3, 2, 4)).tolist()
    with pytest.raises(ModelError, match="A\\[0\\]"):
        load_model(data)


def test_unnormalised_A_rejected():
    data = model_to_dict(tmaze_model())
    data["A"][0][0][0][0] = 4.0
    with pytest.raises(ModelError, match="sum to 1"):
        load_model(data)


def test_blank_observation_keeps_context_uniform():
    model = tmaze_model()
    qs, fe = infer_states(model, [0], model.D)
    assert qs[0] == pytest.approx([0.5, 0.5], abs=1e-12)
    assert qs[1][0] == pytest.approx(1.0, abs=1e-12)
    assert math.isfinite(fe)


def test_cue_observation_identifies_context():
    model = tmaze_model()
    qs, _ = infer_states(model, [1], [np.array([0.5, 0.5]), np.array([0.0, 1.0, 0.0, 0.0])])
    assert qs[0][0] == pytest.approx(1.0, abs=1e-9)
    assert qs[0][1] == pytest.approx(0.0, abs=1e-9)


def test_tmaze_agent_seeks_cue_then_arm():
    agent = CategoricalAgent(tmaze_model(), seed=0, horizon=2, policy_precision=16.0)
    r0 = agent.step(0)
    assert r0.action == 1
    assert "pragmatic" in r0.policies[0]
    assert "state_info_gain" in r0.policies[0]
    assert "param_info_gain" in r0.policies[0]
    assert "why" in r0.explanation
    r1 = agent.step(1)
    assert r1.action == 2


def test_action_masking():
    agent = CategoricalAgent(tmaze_model(), horizon=2)
    r = agent.step(0, available_actions=[0, 2, 3])
    assert r.action != 1
    assert r.action_probs[1] == 0.0


def test_update_preferences_between_steps():
    agent = CategoricalAgent(tmaze_model(), horizon=1)
    agent.update_model(C=[[0.0, 0.0, 0.0, 0.0, 5.0]])
    assert agent.model.C[0][4] == pytest.approx(5.0)


def test_json_roundtrip_reproducible():
    agent = CategoricalAgent(
        tmaze_model(), seed=7, horizon=2, action_temperature=1.0
    )
    agent.step(0)
    payload = agent.save()
    clone = CategoricalAgent.from_json(payload)
    a = json.loads(payload)
    b = json.loads(clone.save())
    assert a["beliefs"] == b["beliefs"]
    assert a["last_action"] == b["last_action"]
    assert a["rng_state"] == b["rng_state"]


def test_learning_changes_counts():
    model = tmaze_model()
    agent = CategoricalAgent(
        model, seed=0, horizon=1, learning=True, learning_rate=1.0, forget=0.0
    )
    before = agent.model.pA[0].copy()
    agent.step(0)
    assert not np.allclose(before, agent.model.pA[0])


def test_orbital_diagnostic_first():
    agent = CategoricalAgent(orbital_model(), seed=0, horizon=2)
    r = agent.step(0)
    assert r.action == 1


def test_mulberry_deterministic():
    a = Mulberry32(42)
    b = Mulberry32(42)
    xs = [a.random() for _ in range(8)]
    ys = [b.random() for _ in range(8)]
    assert xs == ys


def test_policy_scores_have_parts():
    model = tmaze_model()
    qs, _ = infer_states(model, [0], model.D)
    scores = score_policies(
        model,
        qs,
        horizon=2,
        max_policies=256,
        seed=0,
        learn_params=False,
        available_actions=None,
    )
    assert len(scores) == 16
    assert all(math.isfinite(s.efe) for s in scores)


def _identity_action_model(n_actions: int):
    n = 2
    A = np.eye(n).tolist()
    B = np.stack([np.eye(n)] * n_actions, axis=-1).tolist()
    return load_model(
        {
            "schema": "aice.categorical.v1",
            "state_factors": [{"name": "s", "n": n}],
            "observation_modalities": [{"name": "o", "n": n}],
            "A": [A],
            "B": [B],
            "C": [[0.0, 0.0]],
            "D": [[0.5, 0.5]],
        }
    )


def test_pruned_policies_balanced_and_uniform_first_action():
    n_act, horizon, cap = 4, 5, 12
    pols, mode = enumerate_policies(n_act, horizon, cap, seed=0)
    assert mode == "pruned"
    quota = cap // n_act
    assert len(pols) == n_act * quota
    counts = [0] * n_act
    for p in pols:
        counts[p[0]] += 1
        assert len(p) == horizon
    assert counts == [quota] * n_act
    for a in range(n_act):
        assert [a] * horizon in pols

    agent = CategoricalAgent(
        _identity_action_model(n_act), seed=0, horizon=horizon, max_policies=cap
    )
    result = agent.step(0)
    assert result.action_probs == pytest.approx([1.0 / n_act] * n_act, abs=1e-12)


def test_pruned_15_actions_horizon_6_is_cheap():
    import time

    t0 = time.perf_counter()
    pols, mode = enumerate_policies(15, 6, 256, seed=0)
    enumerate_ms = (time.perf_counter() - t0) * 1000
    assert mode == "pruned"
    assert len(pols) == 15 * (256 // 15)
    assert enumerate_ms < 200.0

    agent = CategoricalAgent(
        _identity_action_model(15), seed=0, horizon=6, max_policies=256
    )
    t1 = time.perf_counter()
    result = agent.step(0)
    step_s = time.perf_counter() - t1
    assert step_s < 2.0
    assert result.action_probs == pytest.approx([1.0 / 15] * 15, abs=1e-12)


def test_rejects_non_integer_observation_and_action():
    agent = CategoricalAgent(tmaze_model(), horizon=1)
    with pytest.raises(ModelError, match="integer"):
        agent.step(1.7)
    with pytest.raises(ModelError, match="integer"):
        agent.step(float("nan"))
    with pytest.raises(ModelError, match="integer"):
        agent.step([0.0])
    with pytest.raises(ModelError, match="integer"):
        agent.step(0, available_actions=[1.7])
    with pytest.raises(ModelError, match="integer"):
        agent.step(True)
