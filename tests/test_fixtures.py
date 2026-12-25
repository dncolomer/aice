import json
from pathlib import Path

import numpy as np

from aice.categorical import CategoricalAgent, load_model
from aice.categorical.infer import enumerate_policies, infer_states, score_policies
from aice.categorical.math import Mulberry32

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "categorical_v1.json"


def _load():
    return json.loads(FIXTURE.read_text())


def test_fixture_state_inference():
    fx = _load()
    tol = fx["tolerance_abs"]
    model = load_model(fx["tmaze"]["model"])
    qs, fe = infer_states(model, fx["tmaze"]["observation"], model.D)
    for got, exp in zip(qs, fx["tmaze"]["beliefs"]):
        np.testing.assert_allclose(got, exp, atol=tol, rtol=0)
    assert abs(fe - fx["tmaze"]["free_energy"]) <= tol


def test_fixture_expected_free_energy():
    fx = _load()
    tol = fx["tolerance_abs"]
    model = load_model(fx["tmaze"]["model"])
    qs, _ = infer_states(model, fx["tmaze"]["observation"], model.D)
    scores = score_policies(
        model, qs, horizon=2, max_policies=256, seed=0, learn_params=False, available_actions=None
    )
    for got, exp in zip(scores, fx["tmaze"]["policies"]):
        assert got.actions == exp["actions"]
        assert abs(got.efe - exp["efe"]) <= tol
        assert abs(got.pragmatic - exp["pragmatic"]) <= tol
        assert abs(got.state_info_gain - exp["state_info_gain"]) <= tol
        assert abs(got.param_info_gain - exp["param_info_gain"]) <= tol


def test_fixture_action_probabilities():
    fx = _load()
    tol = fx["tolerance_abs"]
    agent = CategoricalAgent(load_model(fx["tmaze"]["model"]), seed=0, horizon=2, policy_precision=16.0)
    step0 = agent.step(0)
    np.testing.assert_allclose(step0.action_probs, fx["tmaze"]["step0"]["action_probs"], atol=tol)
    assert step0.action == fx["tmaze"]["step0"]["action"]
    step1 = agent.step(1)
    assert step1.action == fx["tmaze"]["step1_obs_cue_left"]["action"]
    np.testing.assert_allclose(
        step1.action_probs, fx["tmaze"]["step1_obs_cue_left"]["action_probs"], atol=tol
    )


def test_fixture_learning():
    fx = _load()
    tol = fx["tolerance_abs"]
    agent = CategoricalAgent(
        load_model(fx["tmaze"]["model"]), seed=0, horizon=1, learning=True, learning_rate=1.0
    )
    agent.step(0)
    np.testing.assert_allclose(agent.model.pA[0], fx["learning"]["pA_after_blank"], atol=tol)
    np.testing.assert_allclose(agent.model.A[0], fx["learning"]["A_after_blank"], atol=tol)


def test_fixture_two_modality_and_rng():
    fx = _load()
    tol = fx["tolerance_abs"]
    model = load_model(fx["two_modality"]["model"])
    qs, fe = infer_states(model, fx["two_modality"]["observation"], model.D)
    for got, exp in zip(qs, fx["two_modality"]["beliefs"]):
        np.testing.assert_allclose(got, exp, atol=tol, rtol=0)
    assert abs(fe - fx["two_modality"]["free_energy"]) <= tol
    rng = Mulberry32(fx["rng"]["seed"])
    draws = [rng.random() for _ in fx["rng"]["draws"]]
    np.testing.assert_allclose(draws, fx["rng"]["draws"], atol=tol)


def test_fixture_balanced_prune_list():
    fx = _load()
    pr = fx["prune"]
    pols, mode = enumerate_policies(
        pr["n_actions"], pr["horizon"], pr["max_policies"], pr["seed"]
    )
    assert mode == pr["mode"]
    assert pols == pr["policies"]
