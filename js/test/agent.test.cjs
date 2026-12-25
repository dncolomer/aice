const { test } = require("node:test");
const assert = require("node:assert/strict");
const { CategoricalAgent, tmazeModel, ModelError } = require("../../dist");

test("T-maze seeks cue then the cued arm", () => {
  const agent = new CategoricalAgent(tmazeModel(), { seed: 0, horizon: 2 });
  const r0 = agent.step(0);
  assert.equal(r0.action, 1);
  assert.ok(r0.explanation.why);
  const r1 = agent.step(1);
  assert.equal(r1.action, 2);
});

test("rejects an empty action mask", () => {
  const agent = new CategoricalAgent(tmazeModel(), { horizon: 1 });
  assert.throws(() => agent.step(0, []), ModelError);
});

test("JSON restore continues the same policy", () => {
  const agent = new CategoricalAgent(tmazeModel(), { seed: 3, horizon: 2 });
  agent.step(0);
  const clone = CategoricalAgent.fromJSON(agent.toJSON());
  const a = agent.step(1);
  const b = clone.step(1);
  assert.equal(a.action, b.action);
  assert.deepEqual(a.beliefs, b.beliefs);
});
