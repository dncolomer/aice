"""Neutral example models: diagnostic T-maze and orbital fault isolation."""

from __future__ import annotations

import numpy as np

from aice.categorical.model import CategoricalModel, Factor, validate_model


def tmaze_model() -> CategoricalModel:
    """Two-factor T-maze: hidden context (rewarded arm) and location.

    Observations: blank, cue-left, cue-right, reward, punish.
    Actions: go-start, go-cue, go-left, go-right.
    """
    n_ctx, n_loc, n_obs, n_act = 2, 4, 5, 4
    START, CUE, LEFT, RIGHT = 0, 1, 2, 3
    BLANK, CUE_L, CUE_R, REWARD, PUNISH = 0, 1, 2, 3, 4
    A = np.zeros((n_obs, n_ctx, n_loc), dtype=np.float64)
    for ctx in range(n_ctx):
        A[BLANK, ctx, START] = 1.0
        A[CUE_L if ctx == 0 else CUE_R, ctx, CUE] = 1.0
        A[REWARD if ctx == 0 else PUNISH, ctx, LEFT] = 1.0
        A[REWARD if ctx == 1 else PUNISH, ctx, RIGHT] = 1.0
    B_ctx = np.zeros((n_ctx, n_ctx, 1), dtype=np.float64)
    B_ctx[:, :, 0] = np.eye(n_ctx)
    B_loc = np.zeros((n_loc, n_loc, n_act), dtype=np.float64)
    for a in range(n_act):
        B_loc[a, :, a] = 1.0
    C = np.array([0.0, 0.0, 0.0, 2.0, -2.0], dtype=np.float64)
    D_ctx = np.array([0.5, 0.5], dtype=np.float64)
    D_loc = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return validate_model(
        CategoricalModel(
            state_factors=[Factor("context", n_ctx), Factor("location", n_loc)],
            observation_modalities=[Factor("obs", n_obs)],
            A=[A],
            B=[B_ctx, B_loc],
            C=[C],
            D=[D_ctx, D_loc],
            action_costs=np.zeros(n_act, dtype=np.float64),
        )
    )


def orbital_model() -> CategoricalModel:
    """Two-factor orbital diagnostic: hidden fault and location.

    Observations: idle, tele-thermal, tele-attitude, tele-power, success, fail.
    Actions: hub, diagnostic, repair-thermal, repair-attitude, repair-power.
    """
    n_fault, n_loc, n_obs, n_act = 3, 5, 6, 5
    HUB, DIAG, THERMAL, ATTITUDE, POWER = 0, 1, 2, 3, 4
    IDLE, TELE_T, TELE_A, TELE_P, SUCCESS, FAIL = 0, 1, 2, 3, 4, 5
    A = np.zeros((n_obs, n_fault, n_loc), dtype=np.float64)
    tele = [TELE_T, TELE_A, TELE_P]
    repair = [THERMAL, ATTITUDE, POWER]
    for fault in range(n_fault):
        A[IDLE, fault, HUB] = 1.0
        A[tele[fault], fault, DIAG] = 1.0
        for loc, target in zip(repair, range(3)):
            A[SUCCESS if fault == target else FAIL, fault, loc] = 1.0
    B_f = np.zeros((n_fault, n_fault, 1), dtype=np.float64)
    B_f[:, :, 0] = np.eye(n_fault)
    B_loc = np.zeros((n_loc, n_loc, n_act), dtype=np.float64)
    for a in range(n_act):
        B_loc[a, :, a] = 1.0
    C = np.array([0.0, 0.0, 0.0, 0.0, 2.0, -2.0], dtype=np.float64)
    D_f = np.ones(n_fault, dtype=np.float64) / n_fault
    D_loc = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return validate_model(
        CategoricalModel(
            state_factors=[Factor("fault", n_fault), Factor("location", n_loc)],
            observation_modalities=[Factor("obs", n_obs)],
            A=[A],
            B=[B_f, B_loc],
            C=[C],
            D=[D_f, D_loc],
            action_costs=np.zeros(n_act, dtype=np.float64),
        )
    )
