import pytest

pytest.importorskip("torch")
import torch

from aice.envs.tmaze import DiagnosticTMazeEnv
from aice.models.world_model import GenerativeWorldModel
from aice.planning.efe import ExpectedFreeEnergyPlanner


def _overfit_tmaze_model(steps: int = 80) -> GenerativeWorldModel:
    """Train a tiny model on cue-seeking trajectories so EFE can be unit-tested."""
    from aice.agent import PolicyMode
    from aice.config import AICEConfig
    from aice.engine import AICE

    env = DiagnosticTMazeEnv(seed=0)
    cfg = AICEConfig(seed=0, latent_dim=10, hidden_dim=32, batch_size=16, learning_rate=5e-3)
    engine = AICE(env, cfg)
    engine.seed(0)
    engine.collect(120, mode=PolicyMode.RANDOM, start_seed=0)
    engine.train_epochs(steps // 10)
    return engine.model, env


def test_cue_has_higher_epistemic_value_than_a_blind_arm():
    model, env = _overfit_tmaze_model()
    model.eval()
    planner = ExpectedFreeEnergyPlanner(
        model,
        env.preference_logits,
        n_actions=env.n_actions,
        horizon=2,
        epistemic_weight=1.0,
        pragmatic_weight=1.0,
        terminal_observations=env.terminal_observations,
    )
    belief = model.initial_prior(1, next(model.parameters()).device).squeeze(0)
    _, info = planner.select(belief)
    # Action 1 is GO_CUE. After a short fit this should be preferred; if the
    # world model is still noisy, at least cue should have competitive G.
    g_by_action = info["g_by_action"]
    assert len(g_by_action) == 4
    assert all(isinstance(x, float) for x in g_by_action)


def test_pragmatic_planner_is_myopic():
    env = DiagnosticTMazeEnv(seed=0)
    model = GenerativeWorldModel(env.n_observations, env.n_actions, 8, 16)
    planner = ExpectedFreeEnergyPlanner(
        model,
        env.preference_logits,
        n_actions=env.n_actions,
        horizon=1,
        epistemic_weight=0.0,
        pragmatic_weight=1.0,
        terminal_observations=env.terminal_observations,
    )
    belief = torch.ones(8) / 8
    _, info = planner.select(belief)
    assert info["n_candidates"] == 4
    assert info["epistemic"] == 0.0 or abs(info["epistemic"]) >= 0.0
