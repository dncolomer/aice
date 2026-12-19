from aice.envs.orbital import DIAG, OrbitalDiagnosticEnv
from aice.envs.tmaze import CUE, CUE_LEFT, CUE_RIGHT, GO_CUE, DiagnosticTMazeEnv


def test_tmaze_cue_reveals_context_and_arms_are_terminal():
    env = DiagnosticTMazeEnv(seed=0)
    env.reset(seed=3)
    ctx = env.hidden_context()
    result = env.step(GO_CUE)
    assert env._loc == CUE
    assert result.observation in (CUE_LEFT, CUE_RIGHT)
    assert result.observation == (CUE_LEFT if ctx == 0 else CUE_RIGHT)
    assert not result.done


def test_tmaze_wrong_arm_fails():
    env = DiagnosticTMazeEnv(seed=0)
    env.reset(seed=1)
    ctx = env.hidden_context()
    wrong = 3 if ctx == 0 else 2
    result = env.step(wrong)
    assert result.done
    assert result.info["success"] is False
    assert result.reward < 0


def test_orbital_diagnostic_then_correct_repair():
    env = OrbitalDiagnosticEnv(seed=0)
    env.reset(seed=4)
    fault = env.hidden_context()
    cue = env.step(DIAG)
    assert not cue.done
    repair = {0: 2, 1: 3, 2: 4}[fault]
    result = env.step(repair)
    assert result.info["success"] is True
    assert result.done
