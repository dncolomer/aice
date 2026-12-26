const { test } = require("node:test");
const assert = require("node:assert/strict");
const {
  CategoricalAgent,
  COMPUTATIONAL_PHENOTYPES,
  COMPUTATIONAL_PHENOTYPE_IDS,
  createPhenotype,
  getPhenotype,
  listPhenotypes,
  phenotypeToAgentConfig,
  tmazeModel,
  modelToDict,
  modelFromDict,
  ModelError,
} = require("../../dist");

function shannonEntropy(probs) {
  let h = 0;
  for (const p of probs) {
    if (p > 1e-15) h -= p * Math.log(p);
  }
  return h;
}

test("all 5 built-in computational phenotypes are registered and valid", () => {
  assert.deepEqual(COMPUTATIONAL_PHENOTYPE_IDS, [
    "deliberative_planner",
    "epistemic_explorer",
    "habitual_executor",
    "myopic_pragmatist",
    "imprecise_agent",
  ]);
  const list = listPhenotypes();
  assert.equal(list.length, 5);
  for (const p of list) {
    assert.equal(getPhenotype(p.id), p);
    assert.ok(p.horizon >= 1);
    assert.ok(p.policyPrecision > 0);
    assert.ok(p.epistemicWeight >= 0);
    assert.ok(p.pragmaticWeight >= 0);
    assert.ok(p.habitPriorStrength >= 0);
    assert.ok(p.actionTemperature >= 0);
  }
});

test("unknown phenotype and invalid custom specs throw ModelError", () => {
  assert.throws(() => getPhenotype("nonexistent"), ModelError);
  assert.throws(
    () =>
      createPhenotype({
        id: "bad_horizon",
        horizon: 0,
        policyPrecision: 4,
        epistemicWeight: 1,
        pragmaticWeight: 1,
        habitPriorStrength: 1,
        actionTemperature: 0,
      }),
    ModelError
  );
  assert.throws(
    () =>
      createPhenotype({
        id: "bad_precision",
        horizon: 1,
        policyPrecision: 0,
        epistemicWeight: 1,
        pragmaticWeight: 1,
        habitPriorStrength: 1,
        actionTemperature: 0,
      }),
    ModelError
  );
  assert.throws(
    () =>
      createPhenotype({
        id: "bad_epistemic",
        horizon: 1,
        policyPrecision: 4,
        epistemicWeight: -0.5,
        pragmaticWeight: 1,
        habitPriorStrength: 1,
        actionTemperature: 0,
      }),
    ModelError
  );
});

test("5 computational phenotypes produce distinct policy distributions on a habit-biased T-maze", () => {
  // Build a T-maze where action 0 has a strong habit prior E=[0.85, 0.05, 0.05, 0.05]
  // and action 2 has a modest immediate pragmatic payoff while action 1 is the cue.
  const base = modelToDict(tmazeModel());
  base.C = base.C.map((mod) => mod.map((v) => v * 0.35));
  base.action_costs = [0.0, 0.8, 0.0, 0.0];
  base.E = [0.82, 0.06, 0.06, 0.06];
  const model = modelFromDict(base);

  const results = {};
  for (const id of COMPUTATIONAL_PHENOTYPE_IDS) {
    const agent = new CategoricalAgent(model, phenotypeToAgentConfig(id, { seed: 42 }));
    results[id] = agent.step(0);
  }

  // Every pair of phenotypes must produce a measurably distinct actionProbs vector
  for (let i = 0; i < COMPUTATIONAL_PHENOTYPE_IDS.length; i++) {
    for (let j = i + 1; j < COMPUTATIONAL_PHENOTYPE_IDS.length; j++) {
      const a = results[COMPUTATIONAL_PHENOTYPE_IDS[i]].actionProbs;
      const b = results[COMPUTATIONAL_PHENOTYPE_IDS[j]].actionProbs;
      const l1 = a.reduce((acc, v, k) => acc + Math.abs(v - b[k]), 0);
      assert.ok(
        l1 > 1e-3,
        `Expected distinct action distributions for ${COMPUTATIONAL_PHENOTYPE_IDS[i]} vs ${COMPUTATIONAL_PHENOTYPE_IDS[j]}, got L1=${l1}`
      );
    }
  }

  // Epistemic explorer favors costly cue-seeking (action 1) more strongly than deliberative planner
  assert.ok(
    results.epistemic_explorer.actionProbs[1] > results.deliberative_planner.actionProbs[1]
  );

  // Habitual executor puts highest mass on habitual action 0
  assert.ok(
    results.habitual_executor.actionProbs[0] > results.deliberative_planner.actionProbs[0]
  );
  assert.ok(
    results.habitual_executor.actionProbs[0] > results.epistemic_explorer.actionProbs[0]
  );

  // Imprecise agent has higher action-distribution entropy than deliberative planner
  const hImprecise = shannonEntropy(results.imprecise_agent.actionProbs);
  const hDelib = shannonEntropy(results.deliberative_planner.actionProbs);
  assert.ok(hImprecise > hDelib, `Expected imprecise entropy ${hImprecise} > deliberative ${hDelib}`);

  // Myopic pragmatist puts less mass on 2-step cue-seeking than deliberative planner
  assert.ok(
    results.myopic_pragmatist.actionProbs[1] < results.deliberative_planner.actionProbs[1]
  );
});

test("JSON round-trip preserves computational phenotype weights and phenotypeId", () => {
  const agent = new CategoricalAgent(tmazeModel(), {
    phenotype: "epistemic_explorer",
    seed: 7,
  });
  const r0 = agent.step(0);
  assert.equal(r0.explanation.phenotype_id, "epistemic_explorer");
  assert.equal(r0.explanation.epistemic_weight, COMPUTATIONAL_PHENOTYPES.epistemic_explorer.epistemicWeight);

  const restored = CategoricalAgent.fromJSON(agent.toJSON());
  assert.equal(restored.config.phenotypeId, "epistemic_explorer");
  assert.equal(restored.config.epistemicWeight, agent.config.epistemicWeight);
  assert.equal(restored.config.pragmaticWeight, agent.config.pragmaticWeight);
  assert.equal(restored.config.habitPriorStrength, agent.config.habitPriorStrength);

  const a = agent.step(1);
  const b = restored.step(1);
  assert.equal(a.action, b.action);
  assert.deepEqual(a.actionProbs, b.actionProbs);
});
