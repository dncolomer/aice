#!/usr/bin/env python3
"""Independent numeric references from inferactively-pymdp (PyPI).

Writes fixtures/pymdp_inferactively.json. Development-only: needs
``inferactively-pymdp`` with ``pymdp.maths``. AICE is compared after converting
C to log(softmax(C)), which is what pymdp 0.0.7.1 uses for utility.
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aice.categorical.infer import (  # noqa: E402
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
from aice.categorical.math import softmax  # noqa: E402
from aice.categorical.model import model_from_dict  # noqa: E402


def _oa(*arrays: np.ndarray) -> np.ndarray:
    out = np.empty(len(arrays), dtype=object)
    for i, a in enumerate(arrays):
        out[i] = np.array(a, dtype=np.float64)
    return out


def _log_softmax(c: np.ndarray) -> np.ndarray:
    p = softmax(np.asarray(c, dtype=np.float64))
    return np.log(p + 1e-16)


def _tolist(x):
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return [_tolist(v) for v in x]
        return np.asarray(x, dtype=np.float64).tolist()
    if isinstance(x, (list, tuple)):
        return [_tolist(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def one_factor_models():
    A = np.array([[0.9, 0.2], [0.1, 0.8]], dtype=np.float64)
    B = np.zeros((2, 2, 2), dtype=np.float64)
    B[:, :, 0] = np.eye(2)
    B[:, :, 1] = np.array([[0.2, 0.8], [0.8, 0.2]])
    C = np.array([1.0, 0.0], dtype=np.float64)
    D = np.array([0.5, 0.5], dtype=np.float64)
    pA = np.array([[8.0, 2.0], [2.0, 8.0]], dtype=np.float64)
    pB = np.ones((2, 2, 2), dtype=np.float64) * 4.0
    pB[:, :, 0] = np.array([[10.0, 1.0], [1.0, 10.0]])
    return A, B, C, D, pA, pB


def two_factor_models():
    A = np.zeros((3, 2, 2), dtype=np.float64)
    A[0, :, 0] = [0.8, 0.8]
    A[1, :, 0] = [0.15, 0.05]
    A[2, :, 0] = [0.05, 0.15]
    A[0, :, 1] = [0.1, 0.1]
    A[1, :, 1] = [0.8, 0.1]
    A[2, :, 1] = [0.1, 0.8]
    B0 = np.zeros((2, 2, 1), dtype=np.float64)
    B0[:, :, 0] = np.array([[0.9, 0.1], [0.1, 0.9]])
    B1 = np.zeros((2, 2, 2), dtype=np.float64)
    B1[:, :, 0] = np.eye(2)
    B1[:, :, 1] = np.array([[0.3, 0.7], [0.7, 0.3]])
    C = np.array([0.0, 1.0, -1.0], dtype=np.float64)
    D0 = np.array([0.6, 0.4], dtype=np.float64)
    D1 = np.array([0.7, 0.3], dtype=np.float64)
    pA = A * 10.0 + 1.0
    pB0 = B0 * 8.0 + 1.0
    pB1 = B1 * 8.0 + 1.0
    return A, B0, B1, C, D0, D1, pA, pB0, pB1


def aice_one_factor(A, B, C_aice, D, pA, pB, obs=0):
    model = model_from_dict(
        {
            "schema": "aice.categorical.v1",
            "state_factors": [{"name": "s", "n": 2}],
            "observation_modalities": [{"name": "o", "n": 2}],
            "A": [A.tolist()],
            "B": [B.tolist()],
            "C": [C_aice.tolist()],
            "D": [D.tolist()],
            "pA": [pA.tolist()],
            "pB": [pB.tolist()],
        }
    )
    qs, fe = infer_states(model, [obs], model.D, num_iter=16)
    qn = expected_states(qs, model.B, 0)
    qo = expected_obs(qn, model.A)
    util = expected_utility(qo, model.C)
    sig = state_info_gain(qn, model.A)
    pig_a = param_info_gain_A(model.pA, qo, qn)
    pig_b = param_info_gain_B(model.pB, qn, qs, 0)
    scores = score_policies(
        model, qs, horizon=1, max_policies=16, seed=0, learn_params=True, available_actions=None
    )
    learn_dirichlet(model, [obs], qs, None, None, lr=1.0, forget=0.0)
    pA_after = [p.copy() for p in model.pA]
    model2 = model_from_dict(
        {
            "schema": "aice.categorical.v1",
            "state_factors": [{"name": "s", "n": 2}],
            "observation_modalities": [{"name": "o", "n": 2}],
            "A": [A.tolist()],
            "B": [B.tolist()],
            "C": [C_aice.tolist()],
            "D": [D.tolist()],
            "pA": [pA.tolist()],
            "pB": [pB.tolist()],
        }
    )
    qs2, _ = infer_states(model2, [obs], model2.D)
    learn_dirichlet(model2, [obs], qs2, qs, 1, lr=1.0, forget=0.0)
    return {
        "beliefs": [q.tolist() for q in qs],
        "free_energy": float(fe),
        "utility_action0": float(util),
        "state_info_gain_action0": float(sig),
        "param_info_gain_A_action0": float(pig_a),
        "param_info_gain_B_action0": float(pig_b),
        "q_pi": [float(s.neg_efe) for s in scores],
        "efe_parts": [
            {
                "actions": s.actions,
                "pragmatic": s.pragmatic,
                "state_info_gain": s.state_info_gain,
                "param_info_gain": s.param_info_gain,
                "neg_efe": s.neg_efe,
            }
            for s in scores
        ],
        "pA_after_obs": pA_after[0].tolist(),
        "pB_after_action1": model2.pB[0].tolist(),
    }


def main() -> None:
    try:
        import pymdp
        from pymdp.agent import Agent
        from pymdp import control, learning, maths, utils
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"inferactively-pymdp is not importable ({type(exc).__name__}: {exc}). "
            "Install a version that provides pymdp.maths (PyPI: inferactively-pymdp)."
        ) from exc

    try:
        pkg_ver = version("inferactively-pymdp")
    except PackageNotFoundError:
        pkg_ver = getattr(pymdp, "__version__", "unknown")

    if not hasattr(maths, "spm_wnorm"):
        raise SystemExit("installed pymdp has no pymdp.maths.spm_wnorm; need infer-actively")

    A, B, C, D, pA, pB = one_factor_models()
    C_aice = _log_softmax(C)

    A_oa, B_oa, C_oa, D_oa = _oa(A), _oa(B), _oa(C), _oa(D)
    pA_oa, pB_oa = _oa(pA.copy()), _oa(pB.copy())
    agent = Agent(
        A=A_oa,
        B=B_oa,
        C=C_oa,
        D=D_oa,
        pA=pA_oa,
        pB=pB_oa,
        policy_len=1,
        inference_algo="VANILLA",
        gamma=16.0,
        use_utility=True,
        use_states_info_gain=True,
        use_param_info_gain=True,
    )
    agent.inference_params = {"num_iter": 16, "dF": 1.0, "dF_tol": 0.0}
    qs = agent.infer_states([0])
    prior_log = maths.spm_log_obj_array(D_oa)
    ll = maths.spm_log_single(maths.get_joint_likelihood(A_oa, utils.onehot(0, 2), [2]))
    fe = float(np.squeeze(maths.calc_free_energy(qs, prior_log, 1, likelihood=ll)))

    def _scalar(x):
        return float(np.asarray(x, dtype=np.float64).reshape(-1)[0])

    def policy_neg_efe(qs_now, B_now, A_now, C_now, pA_now, pB_now, policies):
        G_out = []
        for policy in policies:
            qs_pi = control.get_expected_states(qs_now, B_now, policy)
            qo_pi = control.get_expected_obs(qs_pi, A_now)
            g = 0.0
            g += _scalar(control.calc_expected_utility(qo_pi, C_now))
            g += _scalar(control.calc_states_info_gain(A_now, qs_pi))
            g += _scalar(control.calc_pA_info_gain(pA_now, qo_pi, qs_pi))
            g += _scalar(control.calc_pB_info_gain(pB_now, qs_pi, qs_now, policy))
            G_out.append(g)
        G_arr = np.array(G_out, dtype=np.float64)
        q = maths.softmax(G_arr * 16.0 + maths.spm_log_single(np.ones(len(G_out)) / len(G_out)))
        return q, G_arr

    q_pi, G = policy_neg_efe(qs, B_oa, A_oa, C_oa, pA_oa, pB_oa, agent.policies)

    qs_pi = control.get_expected_states(qs, B_oa, np.array([[0]]))
    qo_pi = control.get_expected_obs(qs_pi, A_oa)
    util = _scalar(control.calc_expected_utility(qo_pi, C_oa))
    sig = _scalar(control.calc_states_info_gain(A_oa, qs_pi))
    pig_a = _scalar(control.calc_pA_info_gain(pA_oa, qo_pi, qs_pi))
    pig_b = _scalar(control.calc_pB_info_gain(pB_oa, qs_pi, qs, np.array([[0]])))

    qA = learning.update_obs_likelihood_dirichlet(_oa(pA.copy()), A_oa, [0], qs, lr=1.0)
    qB = learning.update_state_likelihood_dirichlet(
        _oa(pB.copy()), B_oa, np.array([1]), qs, qs, lr=1.0
    )

    one = {
        "observation": [0],
        "C_pymdp": C.tolist(),
        "C_aice_log_softmax": C_aice.tolist(),
        "c_conversion": "AICE C = log(softmax(pymdp C)); pymdp 0.0.7.1 softmaxes C then logs it for utility",
        "beliefs": [np.asarray(q, dtype=np.float64).tolist() for q in qs],
        "free_energy": fe,
        "utility_action0": util,
        "state_info_gain_action0": sig,
        "param_info_gain_A_action0": pig_a,
        "param_info_gain_B_action0": pig_b,
        "q_pi": np.asarray(q_pi, dtype=np.float64).tolist(),
        "neg_efe_G": np.asarray(G, dtype=np.float64).tolist(),
        "pA_after_obs": np.asarray(qA[0], dtype=np.float64).tolist(),
        "pB_after_action1": np.asarray(qB[0], dtype=np.float64).tolist(),
        "policies": [np.asarray(p).tolist() for p in agent.policies],
    }

    A2, B0, B1, C2, D0, D1, pA2, pB0, pB1 = two_factor_models()
    C2_aice = _log_softmax(C2)
    A2_oa = _oa(A2)
    B2_oa = _oa(B0, B1)
    C2_oa = _oa(C2)
    D2_oa = _oa(D0, D1)
    pA2_oa = _oa(pA2.copy())
    pB2_oa = _oa(pB0.copy(), pB1.copy())
    agent2 = Agent(
        A=A2_oa,
        B=B2_oa,
        C=C2_oa,
        D=D2_oa,
        pA=pA2_oa,
        pB=pB2_oa,
        policy_len=1,
        inference_algo="VANILLA",
        gamma=16.0,
        use_utility=True,
        use_states_info_gain=True,
        use_param_info_gain=True,
        control_fac_idx=[1],
    )
    agent2.inference_params = {"num_iter": 16, "dF": 1.0, "dF_tol": 0.0}
    qs2 = agent2.infer_states([1])
    prior2 = maths.spm_log_obj_array(D2_oa)
    ll2 = maths.spm_log_single(maths.get_joint_likelihood(A2_oa, utils.onehot(1, 3), [2, 2]))
    fe2 = float(np.squeeze(maths.calc_free_energy(qs2, prior2, 2, likelihood=ll2)))
    q_pi2, G2 = policy_neg_efe(qs2, B2_oa, A2_oa, C2_oa, pA2_oa, pB2_oa, agent2.policies)
    qs_pi2 = control.get_expected_states(qs2, B2_oa, np.array([[0, 0]]))
    qo_pi2 = control.get_expected_obs(qs_pi2, A2_oa)
    util2 = _scalar(control.calc_expected_utility(qo_pi2, C2_oa))
    sig2 = _scalar(control.calc_states_info_gain(A2_oa, qs_pi2))
    pig_a2 = _scalar(control.calc_pA_info_gain(pA2_oa, qo_pi2, qs_pi2))
    pig_b2 = _scalar(control.calc_pB_info_gain(pB2_oa, qs_pi2, qs2, np.array([[0, 0]])))
    qA2 = learning.update_obs_likelihood_dirichlet(_oa(pA2.copy()), A2_oa, [1], qs2, lr=1.0)
    qB2 = learning.update_state_likelihood_dirichlet(
        _oa(pB0.copy(), pB1.copy()), B2_oa, np.array([0, 1]), qs2, qs2, lr=1.0
    )

    two = {
        "observation": [1],
        "C_pymdp": C2.tolist(),
        "C_aice_log_softmax": C2_aice.tolist(),
        "beliefs": [np.asarray(q, dtype=np.float64).tolist() for q in qs2],
        "free_energy": fe2,
        "utility_action0": util2,
        "state_info_gain_action0": sig2,
        "param_info_gain_A_action0": pig_a2,
        "param_info_gain_B_action0": pig_b2,
        "q_pi": np.asarray(q_pi2, dtype=np.float64).tolist(),
        "neg_efe_G": np.asarray(G2, dtype=np.float64).tolist(),
        "pA_after_obs": np.asarray(qA2[0], dtype=np.float64).tolist(),
        "pB0_after_action": np.asarray(qB2[0], dtype=np.float64).tolist(),
        "pB1_after_action": np.asarray(qB2[1], dtype=np.float64).tolist(),
        "policies": [np.asarray(p).tolist() for p in agent2.policies],
    }

    aice_one = aice_one_factor(A, B, C_aice, D, pA, pB)
    model2 = model_from_dict(
        {
            "schema": "aice.categorical.v1",
            "state_factors": [{"name": "context", "n": 2}, {"name": "loc", "n": 2}],
            "observation_modalities": [{"name": "o", "n": 3}],
            "A": [A2.tolist()],
            "B": [B0.tolist(), B1.tolist()],
            "C": [C2_aice.tolist()],
            "D": [D0.tolist(), D1.tolist()],
            "pA": [pA2.tolist()],
            "pB": [pB0.tolist(), pB1.tolist()],
        }
    )
    aqs, afe = infer_states(model2, [1], model2.D, num_iter=16)
    qn = expected_states(aqs, model2.B, 0)
    qo = expected_obs(qn, model2.A)
    aice_two = {
        "beliefs": [q.tolist() for q in aqs],
        "free_energy": float(afe),
        "utility_action0": float(expected_utility(qo, model2.C)),
        "state_info_gain_action0": float(state_info_gain(qn, model2.A)),
        "param_info_gain_A_action0": float(param_info_gain_A(model2.pA, qo, qn)),
        "param_info_gain_B_action0": float(param_info_gain_B(model2.pB, qn, aqs, 0)),
    }
    scores2 = score_policies(
        model2, aqs, horizon=1, max_policies=16, seed=0, learn_params=True, available_actions=None
    )
    aice_two["neg_efe"] = [s.neg_efe for s in scores2]
    aice_two["q_pi_from_neg_efe"] = softmax(
        16.0 * np.array([s.neg_efe for s in scores2])
    ).tolist()
    learn_dirichlet(model2, [1], aqs, None, None, lr=1.0, forget=0.0)
    aice_two["pA_after_obs"] = model2.pA[0].tolist()

    diffs: dict[str, float] = {}

    def rec(prefix: str, a, b):
        aa = np.asarray(a, dtype=np.float64).ravel()
        bb = np.asarray(b, dtype=np.float64).ravel()
        diffs[prefix] = float(np.max(np.abs(aa - bb)))

    rec("one.beliefs", one["beliefs"], aice_one["beliefs"])
    rec("one.free_energy", one["free_energy"], aice_one["free_energy"])
    rec("one.utility", one["utility_action0"], aice_one["utility_action0"])
    rec("one.state_ig", one["state_info_gain_action0"], aice_one["state_info_gain_action0"])
    rec("one.pA_ig", one["param_info_gain_A_action0"], aice_one["param_info_gain_A_action0"])
    rec("one.pB_ig", one["param_info_gain_B_action0"], aice_one["param_info_gain_B_action0"])
    rec("one.pA", one["pA_after_obs"], aice_one["pA_after_obs"])
    rec("one.pB", one["pB_after_action1"], aice_one["pB_after_action1"])
    rec("one.neg_efe", one["neg_efe_G"], [s["neg_efe"] for s in aice_one["efe_parts"]])
    rec("two.beliefs", two["beliefs"], aice_two["beliefs"])
    rec("two.free_energy", two["free_energy"], aice_two["free_energy"])
    rec("two.utility", two["utility_action0"], aice_two["utility_action0"])
    rec("two.state_ig", two["state_info_gain_action0"], aice_two["state_info_gain_action0"])
    rec("two.pA_ig", two["param_info_gain_A_action0"], aice_two["param_info_gain_A_action0"])
    rec("two.pB_ig", two["param_info_gain_B_action0"], aice_two["param_info_gain_B_action0"])
    rec("two.pA", two["pA_after_obs"], aice_two["pA_after_obs"])
    rec("two.neg_efe", two["neg_efe_G"], aice_two["neg_efe"])
    rec("two.q_pi", two["q_pi"], aice_two["q_pi_from_neg_efe"])

    payload = {
        "package": "inferactively-pymdp",
        "version": pkg_ver,
        "tolerance_abs": 1e-8,
        "notes": (
            "Values produced by inferactively-pymdp (pymdp.Agent, pymdp.control, "
            "pymdp.learning, pymdp.maths), not by AICE. Tests convert pymdp C with "
            "log(softmax(C)) before scoring AICE utility / policies. Dirichlet "
            "updates use lr=1, no forgetting. Policy length is 1."
        ),
        "one_factor": {
            "model": {
                "schema": "aice.categorical.v1",
                "state_factors": [{"name": "s", "n": 2}],
                "observation_modalities": [{"name": "o", "n": 2}],
                "A": A.tolist(),
                "B": B.tolist(),
                "C_pymdp": C.tolist(),
                "C_aice": C_aice.tolist(),
                "D": D.tolist(),
                "pA": pA.tolist(),
                "pB": pB.tolist(),
            },
            **one,
        },
        "two_factor": {
            "model": {
                "schema": "aice.categorical.v1",
                "state_factors": [{"name": "context", "n": 2}, {"name": "loc", "n": 2}],
                "observation_modalities": [{"name": "o", "n": 3}],
                "A": A2.tolist(),
                "B": [B0.tolist(), B1.tolist()],
                "C_pymdp": C2.tolist(),
                "C_aice": C2_aice.tolist(),
                "D": [D0.tolist(), D1.tolist()],
                "pA": pA2.tolist(),
                "pB": [pB0.tolist(), pB1.tolist()],
            },
            **two,
        },
        "aice_comparison_max_abs_diff": diffs,
    }
    out = ROOT / "fixtures" / "pymdp_inferactively.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out}")
    print("version", pkg_ver)
    print("max diffs:")
    for k, v in sorted(diffs.items(), key=lambda kv: -kv[1]):
        print(f"  {k:24s} {v:.3e}")


if __name__ == "__main__":
    main()
