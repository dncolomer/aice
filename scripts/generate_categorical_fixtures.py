#!/usr/bin/env python3
"""Generate shared numeric fixtures for the Python and TypeScript cores.

Development-only. Tries pymdp 0.0.5 for a side-by-side note; the committed
numbers are produced by AICE so both languages have one source of truth.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aice.categorical import CategoricalAgent, model_to_dict, tmaze_model  # noqa: E402
from aice.categorical.infer import enumerate_policies, infer_states, score_policies  # noqa: E402
from aice.categorical.math import Mulberry32  # noqa: E402

TOLERANCE = 1e-8
PYMDP_NOTE = (
    "This file is the Python/TypeScript contract (values from AICE, abs tol 1e-8). "
    "Independent inferactively-pymdp numbers live in fixtures/pymdp_inferactively.json "
    "(regenerate with scripts/generate_pymdp_reference.py). AICE treats C as log "
    "preference; pymdp 0.0.7.1 softmaxes C then logs it — tests convert C with "
    "log(softmax(C)) before comparing utility and policy probabilities."
)


def _try_pymdp(model) -> dict:
    info: dict = {"available": False, "version": None, "differences": [
        "AICE C is log preference (not softmaxed to a probability then logged).",
        "AICE returns efe (lower better) and the three additive parts of -efe.",
    ]}
    try:
        import pymdp  # type: ignore
        from pymdp import utils  # type: ignore
        from pymdp.maths import calc_free_energy, softmax as pymdp_softmax  # type: ignore

        info["available"] = True
        info["version"] = getattr(pymdp, "__version__", "unknown")

        A = utils.to_obj_array(model.A)
        qs = utils.to_obj_array(model.D)
        obs = [0]
        # Joint likelihood of blank at start.
        ll = np.ones(tuple(model.factor_sizes))
        for m, o in enumerate(obs):
            ll = ll * model.A[m][o]
        prior = utils.to_obj_array([np.log(d + 1e-16) for d in model.D])
        F = float(calc_free_energy(qs, prior, model.n_factors, likelihood=ll))
        info["pymdp_vfe_prior_equals_qs"] = F
        info["pymdp_softmax_check"] = pymdp_softmax(np.array([0.0, 1.0, 0.0])).tolist()
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        msg = str(exc)
        if "infer-actively" not in msg and "utils" in msg:
            info["import_error"] = (
                f"{name}: this environment's 'pymdp' package is not "
                "infer-actively/pymdp (expected pymdp.utils / pymdp.maths)."
            )
        else:
            info["import_error"] = f"{name}: {msg.split('(')[0].strip()}"
    return info


def main() -> None:
    model = tmaze_model()
    qs, fe = infer_states(model, [0], model.D)
    scores = score_policies(
        model, qs, horizon=2, max_policies=256, seed=0, learn_params=False, available_actions=None
    )
    agent = CategoricalAgent(model, seed=0, horizon=2, policy_precision=16.0)
    step0 = agent.step(0)
    step1 = agent.step(1)  # cue-left after going to the cue

    learn_agent = CategoricalAgent(
        tmaze_model(), seed=0, horizon=1, learning=True, learning_rate=1.0
    )
    learn_agent.step(0)

    rng = Mulberry32(1)
    draws = [rng.random() for _ in range(5)]

    two_mod = {
        "schema": "aice.categorical.v1",
        "state_factors": [{"name": "s", "n": 2}, {"name": "u", "n": 2}],
        "observation_modalities": [{"name": "what", "n": 2}, {"name": "where", "n": 2}],
        "A": [
            # what: identity on s, ignore u
            [
                [[1.0, 1.0], [0.0, 0.0]],
                [[0.0, 0.0], [1.0, 1.0]],
            ],
            # where: identity on u, ignore s
            [
                [[1.0, 0.0], [1.0, 0.0]],
                [[0.0, 1.0], [0.0, 1.0]],
            ],
        ],
        "B": [
            np.stack([np.eye(2), np.eye(2)], axis=-1).tolist(),
            # u is controlled: action sets u
            np.stack(
                [
                    np.array([[1.0, 1.0], [0.0, 0.0]]),
                    np.array([[0.0, 0.0], [1.0, 1.0]]),
                ],
                axis=-1,
            ).tolist(),
        ],
        "C": [[1.0, 0.0], [0.0, 0.0]],
        "D": [[0.5, 0.5], [1.0, 0.0]],
    }
    # Fix B[1] construction: B[s', s, a]. Action 0 -> u=0, action 1 -> u=1.
    B_u = np.zeros((2, 2, 2))
    B_u[0, :, 0] = 1.0
    B_u[1, :, 1] = 1.0
    two_mod["B"][1] = B_u.tolist()
    B_s = np.zeros((2, 2, 1))
    B_s[:, :, 0] = np.eye(2)
    two_mod["B"][0] = B_s.tolist()

    from aice.categorical.model import model_from_dict

    m2 = model_from_dict(two_mod)
    qs2, fe2 = infer_states(m2, [0, 0], m2.D)

    prune_policies, prune_mode = enumerate_policies(5, 4, 10, seed=0)

    payload = {
        "tolerance_abs": TOLERANCE,
        "pymdp": _try_pymdp(model),
        "notes": PYMDP_NOTE,
        "tmaze": {
            "model": model_to_dict(model),
            "observation": [0],
            "beliefs": [q.tolist() for q in qs],
            "free_energy": fe,
            "policies": [
                {
                    "actions": s.actions,
                    "efe": s.efe,
                    "pragmatic": s.pragmatic,
                    "state_info_gain": s.state_info_gain,
                    "param_info_gain": s.param_info_gain,
                }
                for s in scores
            ],
            "step0": {
                "action": step0.action,
                "beliefs": step0.beliefs,
                "free_energy": step0.free_energy,
                "action_probs": step0.action_probs,
                "q_pi": step0.q_pi,
            },
            "step1_obs_cue_left": {
                "action": step1.action,
                "beliefs": step1.beliefs,
                "free_energy": step1.free_energy,
                "action_probs": step1.action_probs,
            },
        },
        "learning": {
            "pA_after_blank": learn_agent.model.pA[0].tolist(),
            "A_after_blank": learn_agent.model.A[0].tolist(),
            "pD_after_blank": [p.tolist() for p in learn_agent.model.pD],
        },
        "two_modality": {
            "model": two_mod,
            "observation": [0, 0],
            "beliefs": [q.tolist() for q in qs2],
            "free_energy": fe2,
        },
        "rng": {"seed": 1, "draws": draws},
        "prune": {
            "n_actions": 5,
            "horizon": 4,
            "max_policies": 10,
            "seed": 0,
            "mode": prune_mode,
            "policies": prune_policies,
            "note": (
                "When n^H exceeds max_policies, the kept set is balanced across first "
                "actions (equal quota, repeated-action suffix always included). First-action "
                "probabilities are the unweighted marginal of q(pi); no sampling-weight correction."
            ),
        },
    }
    out = ROOT / "fixtures" / "categorical_v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
