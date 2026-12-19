from aice.agent import PolicyMode
from aice.config import AICEConfig
from aice.engine import AICE
from aice.envs.tmaze import DiagnosticTMazeEnv
from aice.eval import evaluate


def test_random_rollout_shapes():
    env = DiagnosticTMazeEnv(seed=0)
    engine = AICE(env, AICEConfig(seed=0))
    traj, stats = engine.make_agent(PolicyMode.RANDOM).rollout(seed=1)
    assert traj.length >= 2
    assert "success" in stats
    assert traj.observations.ndim == 1


def test_learned_tmaze_agent_seeks_cue_and_beats_random():
    env = DiagnosticTMazeEnv(seed=0)
    cfg = AICEConfig(
        seed=0,
        latent_dim=12,
        hidden_dim=48,
        learning_rate=8e-3,
        batch_size=32,
        planning_horizon=2,
        epistemic_weight=1.25,
        pragmatic_weight=1.0,
        kl_beta=0.25,
    )
    engine = AICE(env, cfg)
    engine.seed(0)
    engine.collect(280, mode=PolicyMode.RANDOM, start_seed=0)
    engine.train_epochs(24)
    report = evaluate(engine, n_episodes=40, start_seed=20_000)
    ai = report["modes"]["active_inference"]
    rnd = report["modes"]["random"]
    prag = report["modes"]["pragmatic"]
    assert ai["success_rate"] > rnd["success_rate"]
    assert ai["success_rate"] > prag["success_rate"]
    assert ai["cue_seek_rate"] > rnd["cue_seek_rate"]
    assert ai["cue_seek_rate"] >= 0.8
    assert ai["success_rate"] >= 0.7
