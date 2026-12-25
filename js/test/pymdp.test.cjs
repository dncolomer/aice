const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const {
  loadModel,
  inferStates,
  scorePolicies,
  enumeratePolicies,
  CategoricalAgent,
  tmazeModel,
  ModelError,
  expectedStates,
  expectedObs,
  expectedUtility,
  stateInfoGain,
  paramInfoGainA,
  paramInfoGainB,
  learnDirichlet,
  softmax,
} = require("../../dist");

const pymdp = JSON.parse(
  fs.readFileSync(path.join(__dirname, "../../fixtures/pymdp_inferactively.json"), "utf8")
);
const fx = JSON.parse(
  fs.readFileSync(path.join(__dirname, "../../fixtures/categorical_v1.json"), "utf8")
);

function close(a, b, t) {
  const aa = flatten(a);
  const bb = flatten(b);
  assert.equal(aa.length, bb.length);
  for (let i = 0; i < aa.length; i++) {
    assert.ok(Math.abs(aa[i] - bb[i]) <= t, `${aa[i]} vs ${bb[i]} (tol ${t})`);
  }
}

function flatten(x) {
  return Array.isArray(x) ? x.flat(Infinity) : [x];
}

function oneModel() {
  const m = pymdp.one_factor.model;
  return loadModel({
    schema: "aice.categorical.v1",
    state_factors: m.state_factors,
    observation_modalities: m.observation_modalities,
    A: [m.A],
    B: [m.B],
    C: [m.C_aice],
    D: [m.D],
    pA: [m.pA],
    pB: [m.pB],
  });
}

function twoModel() {
  const m = pymdp.two_factor.model;
  return loadModel({
    schema: "aice.categorical.v1",
    state_factors: m.state_factors,
    observation_modalities: m.observation_modalities,
    A: [m.A],
    B: m.B,
    C: [m.C_aice],
    D: m.D,
    pA: [m.pA],
    pB: m.pB,
  });
}

test("pymdp fixture is inferactively-pymdp 0.0.7.1", () => {
  assert.equal(pymdp.package, "inferactively-pymdp");
  assert.equal(pymdp.version, "0.0.7.1");
});

test("one-factor pymdp: states, utility, IG, Dirichlet, q(pi)", () => {
  const tol = 1e-8;
  const tolIg = 1e-6;
  const ref = pymdp.one_factor;
  const model = oneModel();
  const { qs, freeEnergy } = inferStates(model, ref.observation, model.D.map((d) => d.slice()), 16);
  close(qs.map((q) => Array.from(q)), ref.beliefs, tol);
  close(freeEnergy, ref.free_energy, tol);
  const qn = expectedStates(qs, model.B, 0);
  const qo = expectedObs(qn, model.A);
  close(expectedUtility(qo, model.C), ref.utility_action0, tol);
  close(stateInfoGain(qn, model.A), ref.state_info_gain_action0, tolIg);
  close(paramInfoGainA(model.pA, qo, qn), ref.param_info_gain_A_action0, tol);
  close(paramInfoGainB(model.pB, qn, qs, 0), ref.param_info_gain_B_action0, tol);
  const scores = scorePolicies(model, qs, {
    horizon: 1,
    maxPolicies: 16,
    seed: 0,
    learnParams: true,
    availableActions: null,
  });
  close(scores.map((s) => s.negEfe), ref.neg_efe_G, tolIg);
  const logits = Float64Array.from(scores.map((s) => 16 * s.negEfe));
  close(Array.from(softmax(logits)), ref.q_pi, tol);
  learnDirichlet(model, ref.observation, qs, null, null, 1, 0);
  close(Array.from(model.pA[0].data), flatten(ref.pA_after_obs), tol);
  const modelB = oneModel();
  const infB = inferStates(modelB, ref.observation, modelB.D.map((d) => d.slice()), 16);
  learnDirichlet(modelB, ref.observation, infB.qs, infB.qs, 1, 1, 0);
  close(Array.from(modelB.pB[0].data), flatten(ref.pB_after_action1), tol);
});

test("two-factor pymdp: states, utility, IG, policies, Dirichlet A", () => {
  const tol = 1e-8;
  const tolIg = 1e-6;
  const ref = pymdp.two_factor;
  const model = twoModel();
  const { qs, freeEnergy } = inferStates(model, ref.observation, model.D.map((d) => d.slice()), 16);
  close(qs.map((q) => Array.from(q)), ref.beliefs, tol);
  close(freeEnergy, ref.free_energy, tol);
  const qn = expectedStates(qs, model.B, 0);
  const qo = expectedObs(qn, model.A);
  close(expectedUtility(qo, model.C), ref.utility_action0, tol);
  close(stateInfoGain(qn, model.A), ref.state_info_gain_action0, tolIg);
  close(paramInfoGainA(model.pA, qo, qn), ref.param_info_gain_A_action0, tol);
  close(paramInfoGainB(model.pB, qn, qs, 0), ref.param_info_gain_B_action0, tol);
  const scores = scorePolicies(model, qs, {
    horizon: 1,
    maxPolicies: 16,
    seed: 0,
    learnParams: true,
    availableActions: null,
  });
  close(scores.map((s) => s.negEfe), ref.neg_efe_G, tolIg);
  close(Array.from(softmax(Float64Array.from(scores.map((s) => 16 * s.negEfe)))), ref.q_pi, tol);
  learnDirichlet(model, ref.observation, qs, null, null, 1, 0);
  close(Array.from(model.pA[0].data), flatten(ref.pA_after_obs), tol);
});

test("pruned policy list matches fixture and first-action probs are uniform", () => {
  const pr = fx.prune;
  const { policies, mode } = enumeratePolicies(pr.n_actions, pr.horizon, pr.max_policies, pr.seed);
  assert.equal(mode, pr.mode);
  assert.deepEqual(policies, pr.policies);

  const nAct = 4;
  const horizon = 5;
  const cap = 12;
  const ident = loadModel({
    schema: "aice.categorical.v1",
    state_factors: [{ name: "s", n: 2 }],
    observation_modalities: [{ name: "o", n: 2 }],
    A: [
      [
        [1, 0],
        [0, 1],
      ],
    ],
    B: [
      [
        [
          [1, 1, 1, 1],
          [0, 0, 0, 0],
        ],
        [
          [0, 0, 0, 0],
          [1, 1, 1, 1],
        ],
      ],
    ],
    C: [[0, 0]],
    D: [[0.5, 0.5]],
  });
  const agent = new CategoricalAgent(ident, { seed: 0, horizon, maxPolicies: cap });
  const r = agent.step(0);
  close(r.actionProbs, [0.25, 0.25, 0.25, 0.25], 1e-12);
});

test("15 actions horizon 6 prune finishes quickly", () => {
  const t0 = Date.now();
  const { policies, mode } = enumeratePolicies(15, 6, 256, 0);
  const ms = Date.now() - t0;
  assert.equal(mode, "pruned");
  assert.equal(policies.length, 15 * Math.floor(256 / 15));
  assert.ok(ms < 200, `enumerate took ${ms}ms`);
  const ident = loadModel({
    schema: "aice.categorical.v1",
    state_factors: [{ name: "s", n: 2 }],
    observation_modalities: [{ name: "o", n: 2 }],
    A: [
      [
        [1, 0],
        [0, 1],
      ],
    ],
    B: [
      Array.from({ length: 2 }, (_, sNext) =>
        Array.from({ length: 2 }, (_, s) => Array.from({ length: 15 }, () => (sNext === s ? 1 : 0)))
      ),
    ],
    C: [[0, 0]],
    D: [[0.5, 0.5]],
  });
  const t1 = Date.now();
  const r = new CategoricalAgent(ident, { seed: 0, horizon: 6, maxPolicies: 256 }).step(0);
  const stepMs = Date.now() - t1;
  assert.ok(stepMs < 2000, `step took ${stepMs}ms`);
  close(r.actionProbs, Array(15).fill(1 / 15), 1e-12);
});

test("rejects non-integer observations and actions", () => {
  const agent = new CategoricalAgent(tmazeModel(), { horizon: 1 });
  assert.throws(() => agent.step(1.7), ModelError);
  assert.throws(() => agent.step(Number.NaN), ModelError);
  assert.throws(() => agent.step([0.5]), ModelError);
  assert.throws(() => agent.step(0, [1.7]), ModelError);
});
