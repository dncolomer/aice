import { Tensor } from "./math.js";
import { type CategoricalModel, validateModel } from "./model.js";

export function tmazeModel(): CategoricalModel {
  const nCtx = 2;
  const nLoc = 4;
  const nObs = 5;
  const nAct = 4;
  const START = 0;
  const CUE = 1;
  const LEFT = 2;
  const RIGHT = 3;
  const BLANK = 0;
  const CUE_L = 1;
  const CUE_R = 2;
  const REWARD = 3;
  const PUNISH = 4;
  const A = Tensor.zeros([nObs, nCtx, nLoc]);
  for (let ctx = 0; ctx < nCtx; ctx++) {
    A.setAt([BLANK, ctx, START], 1);
    A.setAt([ctx === 0 ? CUE_L : CUE_R, ctx, CUE], 1);
    A.setAt([ctx === 0 ? REWARD : PUNISH, ctx, LEFT], 1);
    A.setAt([ctx === 1 ? REWARD : PUNISH, ctx, RIGHT], 1);
  }
  const Bctx = Tensor.zeros([nCtx, nCtx, 1]);
  for (let i = 0; i < nCtx; i++) Bctx.setAt([i, i, 0], 1);
  const Bloc = Tensor.zeros([nLoc, nLoc, nAct]);
  for (let a = 0; a < nAct; a++) {
    for (let s = 0; s < nLoc; s++) Bloc.setAt([a, s, a], 1);
  }
  return validateModel({
    stateFactors: [
      { name: "context", n: nCtx },
      { name: "location", n: nLoc },
    ],
    observationModalities: [{ name: "obs", n: nObs }],
    A: [A],
    B: [Bctx, Bloc],
    C: [Float64Array.from([0, 0, 0, 2, -2])],
    D: [Float64Array.from([0.5, 0.5]), Float64Array.from([1, 0, 0, 0])],
    E: null,
    pA: null,
    pB: null,
    pD: null,
    actionCosts: new Float64Array(nAct),
  });
}

export function orbitalModel(): CategoricalModel {
  const nFault = 3;
  const nLoc = 5;
  const nObs = 6;
  const nAct = 5;
  const HUB = 0;
  const DIAG = 1;
  const repair = [2, 3, 4];
  const IDLE = 0;
  const tele = [1, 2, 3];
  const SUCCESS = 4;
  const FAIL = 5;
  const A = Tensor.zeros([nObs, nFault, nLoc]);
  for (let fault = 0; fault < nFault; fault++) {
    A.setAt([IDLE, fault, HUB], 1);
    A.setAt([tele[fault], fault, DIAG], 1);
    for (let t = 0; t < 3; t++) {
      A.setAt([fault === t ? SUCCESS : FAIL, fault, repair[t]], 1);
    }
  }
  const Bf = Tensor.zeros([nFault, nFault, 1]);
  for (let i = 0; i < nFault; i++) Bf.setAt([i, i, 0], 1);
  const Bloc = Tensor.zeros([nLoc, nLoc, nAct]);
  for (let a = 0; a < nAct; a++) {
    for (let s = 0; s < nLoc; s++) Bloc.setAt([a, s, a], 1);
  }
  return validateModel({
    stateFactors: [
      { name: "fault", n: nFault },
      { name: "location", n: nLoc },
    ],
    observationModalities: [{ name: "obs", n: nObs }],
    A: [A],
    B: [Bf, Bloc],
    C: [Float64Array.from([0, 0, 0, 0, 2, -2])],
    D: [
      Float64Array.from([1 / 3, 1 / 3, 1 / 3]),
      Float64Array.from([1, 0, 0, 0, 0]),
    ],
    E: null,
    pA: null,
    pB: null,
    pD: null,
    actionCosts: new Float64Array(nAct),
  });
}
