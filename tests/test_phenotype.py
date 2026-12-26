"""Tests for generic FEP ComputationalPhenotype presets and agent wiring."""

import math
import pytest

from aice.categorical import (
    COMPUTATIONAL_PHENOTYPES,
    COMPUTATIONAL_PHENOTYPE_IDS,
    CategoricalAgent,
    ModelError,
    create_phenotype,
    get_phenotype,
    list_phenotypes,
    model_from_dict,
    model_to_dict,
    phenotype_to_agent_kwargs,
    tmaze_model,
)


def _entropy(probs):
    return -sum(p * math.log(p) for p in probs if p > 1e-15)


def test_five_builtin_phenotypes_registered():
    assert COMPUTATIONAL_PHENOTYPE_IDS == (
        "deliberative_planner",
        "epistemic_explorer",
        "habitual_executor",
        "myopic_pragmatist",
        "imprecise_agent",
    )
    listed = list_phenotypes()
    assert len(listed) == 5
    for p in listed:
        assert get_phenotype(p.id) == p
        assert p.horizon >= 1
        assert p.policy_precision > 0
        assert p.epistemic_weight >= 0
        assert p.pragmatic_weight >= 0
        assert p.habit_prior_strength >= 0
        assert p.action_temperature >= 0


def test_invalid_phenotypes_rejected():
    with pytest.raises(ModelError):
        get_phenotype("missing")
    with pytest.raises(ModelError):
        create_phenotype(
            id="bad",
            horizon=0,
            policy_precision=4.0,
            epistemic_weight=1.0,
            pragmatic_weight=1.0,
            habit_prior_strength=1.0,
            action_temperature=0.0,
        )
    with pytest.raises(ModelError):
        create_phenotype(
            id="bad_gamma",
            horizon=1,
            policy_precision=0.0,
            epistemic_weight=1.0,
            pragmatic_weight=1.0,
            habit_prior_strength=1.0,
            action_temperature=0.0,
        )


def test_distinct_policy_distributions_on_habit_tmaze():
    base = model_to_dict(tmaze_model())
    base["C"] = [[v * 0.35 for v in mod] for mod in base["C"]]
    base["action_costs"] = [0.0, 0.8, 0.0, 0.0]
    base["E"] = [0.82, 0.06, 0.06, 0.06]
    model = model_from_dict(base)

    results = {}
    for pid in COMPUTATIONAL_PHENOTYPE_IDS:
        agent = CategoricalAgent(model, **phenotype_to_agent_kwargs(pid, seed=42))
        results[pid] = agent.step(0)

    for i, a_id in enumerate(COMPUTATIONAL_PHENOTYPE_IDS):
        for b_id in COMPUTATIONAL_PHENOTYPE_IDS[i + 1 :]:
            l1 = sum(
                abs(x - y)
                for x, y in zip(results[a_id].action_probs, results[b_id].action_probs)
            )
            assert l1 > 1e-3, f"Expected distinct actionProbs for {a_id} vs {b_id}, got L1={l1}"

    assert results["epistemic_explorer"].action_probs[1] > results["deliberative_planner"].action_probs[1]
    assert results["habitual_executor"].action_probs[0] > results["deliberative_planner"].action_probs[0]
    assert _entropy(results["imprecise_agent"].action_probs) > _entropy(
        results["deliberative_planner"].action_probs
    )
    assert results["myopic_pragmatist"].action_probs[1] < results["deliberative_planner"].action_probs[1]


def test_json_roundtrip_with_phenotype():
    agent = CategoricalAgent(tmaze_model(), phenotype="epistemic_explorer", seed=7)
    r0 = agent.step(0)
    assert r0.explanation["phenotype_id"] == "epistemic_explorer"
    assert r0.explanation["epistemic_weight"] == COMPUTATIONAL_PHENOTYPES["epistemic_explorer"].epistemic_weight
    restored = CategoricalAgent.from_json(agent.to_json())
    assert restored.config.phenotype_id == "epistemic_explorer"
    assert restored.config.epistemic_weight == agent.config.epistemic_weight
    a = agent.step(1)
    b = restored.step(1)
    assert a.action == b.action
    assert a.action_probs == b.action_probs
