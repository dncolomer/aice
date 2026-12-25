"""AICE vs independent inferactively-pymdp 0.0.7.1 numbers (committed JSON)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from aice.categorical.infer import (
    expected_obs,
    expected_states,
    expected_utility,
    infer_states,
    learn_dirichlet,
    param_info_gain_A,
    param_info_gain_B,
    score_policies,
    state_info_gain,
)
from aice.categorical.math import softmax
from aice.categorical.model import model_from_dict

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pymdp_inferactively.json"


def _load():
    return json.loads(FIXTURE.read_text())


def _one_model(fx, c_key="C_aice"):
    m = fx["one_factor"]["model"]
    return model_from_dict(
        {
            "schema": "aice.categorical.v1",
            "state_factors": m["state_factors"],
            "observation_modalities": m["observation_modalities"],
            "A": [m["A"]],
            "B": [m["B"]],
            "C": [m[c_key]],
            "D": [m["D"]],
            "pA": [m["pA"]],
            "pB": [m["pB"]],
        }
    )


def _two_model(fx):
    m = fx["two_factor"]["model"]
    return model_from_dict(
        {
            "schema": "aice.categorical.v1",
            "state_factors": m["state_factors"],
            "observation_modalities": m["observation_modalities"],
            "A": [m["A"]],
            "B": m["B"],
            "C": [m["C_aice"]],
            "D": m["D"],
            "pA": [m["pA"]],
            "pB": m["pB"],
        }
    )


def test_pymdp_fixture_records_inferactively_version():
    fx = _load()
    assert fx["package"] == "inferactively-pymdp"
    assert fx["version"] == "0.0.7.1"


def test_pymdp_one_factor_inference_utility_ig_learning_policies():
    fx = _load()
    # State IG uses pymdp's exp(-16) floor vs AICE 1e-16; other terms match ~1e-14.
    tol, tol_ig = 1e-8, 1e-6
    ref = fx["one_factor"]
    model = _one_model(fx)
    qs, fe = infer_states(model, ref["observation"], model.D, num_iter=16)
    for got, exp in zip(qs, ref["beliefs"]):
        np.testing.assert_allclose(got, exp, atol=tol, rtol=0)
    assert abs(fe - ref["free_energy"]) <= tol

    qn = expected_states(qs, model.B, 0)
    qo = expected_obs(qn, model.A)
    assert abs(expected_utility(qo, model.C) - ref["utility_action0"]) <= tol
    assert abs(state_info_gain(qn, model.A) - ref["state_info_gain_action0"]) <= tol_ig
    assert abs(param_info_gain_A(model.pA, qo, qn) - ref["param_info_gain_A_action0"]) <= tol
    assert abs(param_info_gain_B(model.pB, qn, qs, 0) - ref["param_info_gain_B_action0"]) <= tol

    scores = score_policies(
        model, qs, horizon=1, max_policies=16, seed=0, learn_params=True, available_actions=None
    )
    np.testing.assert_allclose(
        [s.neg_efe for s in scores], ref["neg_efe_G"], atol=tol_ig, rtol=0
    )
    q_pi = softmax(16.0 * np.array([s.neg_efe for s in scores], dtype=np.float64))
    np.testing.assert_allclose(q_pi, ref["q_pi"], atol=tol, rtol=0)

    learn_dirichlet(model, ref["observation"], qs, None, None, lr=1.0, forget=0.0)
    np.testing.assert_allclose(model.pA[0], ref["pA_after_obs"], atol=tol, rtol=0)

    model_b = _one_model(fx)
    qs_b, _ = infer_states(model_b, ref["observation"], model_b.D, num_iter=16)
    learn_dirichlet(model_b, ref["observation"], qs_b, qs_b, 1, lr=1.0, forget=0.0)
    np.testing.assert_allclose(model_b.pB[0], ref["pB_after_action1"], atol=tol, rtol=0)


def test_pymdp_several_factors():
    fx = _load()
    tol, tol_ig = 1e-8, 1e-6
    ref = fx["two_factor"]
    model = _two_model(fx)
    qs, fe = infer_states(model, ref["observation"], model.D, num_iter=16)
    for got, exp in zip(qs, ref["beliefs"]):
        np.testing.assert_allclose(got, exp, atol=tol, rtol=0)
    assert abs(fe - ref["free_energy"]) <= tol
    qn = expected_states(qs, model.B, 0)
    qo = expected_obs(qn, model.A)
    assert abs(expected_utility(qo, model.C) - ref["utility_action0"]) <= tol
    assert abs(state_info_gain(qn, model.A) - ref["state_info_gain_action0"]) <= tol_ig
    assert abs(param_info_gain_A(model.pA, qo, qn) - ref["param_info_gain_A_action0"]) <= tol
    assert abs(param_info_gain_B(model.pB, qn, qs, 0) - ref["param_info_gain_B_action0"]) <= tol
    scores = score_policies(
        model, qs, horizon=1, max_policies=16, seed=0, learn_params=True, available_actions=None
    )
    np.testing.assert_allclose(
        [s.neg_efe for s in scores], ref["neg_efe_G"], atol=tol_ig, rtol=0
    )
    q_pi = softmax(16.0 * np.array([s.neg_efe for s in scores], dtype=np.float64))
    np.testing.assert_allclose(q_pi, ref["q_pi"], atol=tol, rtol=0)
    learn_dirichlet(model, ref["observation"], qs, None, None, lr=1.0, forget=0.0)
    np.testing.assert_allclose(model.pA[0], ref["pA_after_obs"], atol=tol, rtol=0)
