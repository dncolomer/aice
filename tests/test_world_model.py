import pytest

pytest.importorskip("torch")
import torch

from aice.config import AICEConfig
from aice.engine import AICE
from aice.envs.tmaze import DiagnosticTMazeEnv
from aice.models.vfe import vfe_loss
from aice.models.world_model import GenerativeWorldModel


def test_vfe_is_finite_and_backward():
    model = GenerativeWorldModel(5, 4, latent_dim=8, hidden_dim=16)
    obs = torch.randint(0, 5, (4, 3))
    actions = torch.randint(0, 4, (4, 3))
    mask = torch.ones(4, 3)
    metrics = vfe_loss(model, obs, actions, mask)
    assert torch.isfinite(metrics["free_energy"])
    metrics["free_energy"].backward()


def test_training_reduces_free_energy():
    env = DiagnosticTMazeEnv(seed=0)
    engine = AICE(env, AICEConfig(seed=0, hidden_dim=24, latent_dim=8, batch_size=16))
    engine.seed(0)
    engine.collect(40, start_seed=0)
    metrics = engine.train_epochs(6)
    assert metrics["free_energy"] < metrics["free_energy_first"]
    assert metrics["free_energy"] < 3.5
