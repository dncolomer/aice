const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const {
  CategoricalAgent,
  loadModel,
  inferStates,
  scorePolicies,
  Mulberry32,
} = require("../../dist");

const fx = JSON.parse(
  fs.readFileSync(path.join(__dirname, "../../fixtures/categorical_v1.json"), "utf8")
);
const tol = fx.tolerance_abs;

function close(a, b, t = tol) {
  if (Array.isArray(a) || Array.isArray(b)) {
    const aa = flatten(a);
    const bb = flatten(b);
    assert.equal(aa.length, bb.length);
    for (let i = 0; i < aa.length; i++) {
      assert.ok(Math.abs(aa[i] - bb[i]) <= t, `${aa[i]} vs ${bb[i]}`);
    }
    return;
  }
  assert.ok(Math.abs(a - b) <= t, `${a} vs ${b}`);
}

function flatten(x) {
  return Array.isArray(x) ? x.flat(Infinity) : [x];
}

test("state inference matches fixture", () => {
  const model = loadModel(fx.tmaze.model);
  const prior = model.D.map((d) => d.slice());
  const { qs, freeEnergy } = inferStates(model, fx.tmaze.observation, prior);
  close(qs.map((q) => Array.from(q)), fx.tmaze.beliefs);
  close(freeEnergy, fx.tmaze.free_energy);
});

test("expected free energy matches fixture", () => {
  const model = loadModel(fx.tmaze.model);
  const { qs } = inferStates(model, fx.tmaze.observation, model.D.map((d) => d.slice()));
  const scores = scorePolicies(model, qs, {
    horizon: 2,
    maxPolicies: 256,
    seed: 0,
    learnParams: false,
    availableActions: null,
  });
  assert.equal(scores.length, fx.tmaze.policies.length);
  scores.forEach((s, i) => {
    const exp = fx.tmaze.policies[i];
    assert.deepEqual(s.actions, exp.actions);
    close(s.efe, exp.efe);
    close(s.pragmatic, exp.pragmatic);
    close(s.stateInfoGain, exp.state_info_gain);
    close(s.paramInfoGain, exp.param_info_gain);
  });
});

test("action probabilities and learning match fixture", () => {
  const agent = new CategoricalAgent(loadModel(fx.tmaze.model), {
    seed: 0,
    horizon: 2,
    policyPrecision: 16,
  });
  const step0 = agent.step(0);
  assert.equal(step0.action, fx.tmaze.step0.action);
  close(step0.actionProbs, fx.tmaze.step0.action_probs);
  const step1 = agent.step(1);
  assert.equal(step1.action, fx.tmaze.step1_obs_cue_left.action);
  close(step1.actionProbs, fx.tmaze.step1_obs_cue_left.action_probs);

  const learner = new CategoricalAgent(loadModel(fx.tmaze.model), {
    seed: 0,
    horizon: 1,
    learning: true,
    learningRate: 1,
  });
  learner.step(0);
  close(Array.from(learner.model.pA[0].data), flatten(fx.learning.pA_after_blank));
});

test("two-modality inference and rng", () => {
  const model = loadModel(fx.two_modality.model);
  const { qs, freeEnergy } = inferStates(
    model,
    fx.two_modality.observation,
    model.D.map((d) => d.slice())
  );
  close(qs.map((q) => Array.from(q)), fx.two_modality.beliefs);
  close(freeEnergy, fx.two_modality.free_energy);
  const rng = new Mulberry32(fx.rng.seed);
  const draws = fx.rng.draws.map(() => rng.random());
  close(draws, fx.rng.draws);
});
