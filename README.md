# AICE

Active Inference Cognitive Engine: an open-source library other projects can use as the **core of an agent**.

There are two ways to use it:

1. **Caller-supplied model (this is the portable core).** You give AICE a discrete generative model (likelihood, transitions, preferences, priors). It infers beliefs, scores policies with expected free energy, and returns an action. This path is **numpy on Python** and **plain TypeScript on Node**. It does not need PyTorch or any native addon.
2. **Learned world model (optional).** A PyTorch module learns one latent state from rollouts on the bundled T-maze and orbital tasks. Same scientific idea, different source of the model.

v0.1 was the learned path only. This release keeps that path and adds the caller-supplied core so a Node service can step an agent without Python.

## Install

**TypeScript / JavaScript** (from GitHub at a pinned commit; not published to npm):

```bash
npm install github:dncolomer/aice#<commit>
```

The package has **no runtime dependencies**. Types ship in `dist/`. Install runs against the committed `dist/` build.

**Python** (numpy is enough for the caller-supplied core):

```bash
pip install -e .
```

The learned world model still needs PyTorch:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[torch,dev]"
```

Python 3.10+ and Node 18+ are enough.

## TypeScript example

```ts
import { CategoricalAgent, tmazeModel } from "aice";

const agent = new CategoricalAgent(tmazeModel(), {
  seed: 0,
  horizon: 2,
  policyPrecision: 16,
  actionTemperature: 0, // 0 = pick the most probable first action
});

const { action, beliefs, freeEnergy, policies, explanation } = agent.step(0);
// action is an integer; explanation.why is a short plain-language record.

agent.updateModel({ C: [[0, 0, 0, 3, -3]] }); // preferences can change between steps
const next = agent.step(1, [0, 1, 2]); // mask unavailable actions
const snapshot = agent.toJSON(); // save / restore
```

`tmazeModel()` is a bundled diagnostic T-maze. In your own app, load JSON instead:

```ts
import { CategoricalAgent, loadModel } from "aice";
const model = loadModel(jsonStringOrObject);
```

## Python example

```python
from aice import CategoricalAgent, tmaze_model

agent = CategoricalAgent(tmaze_model(), seed=0, horizon=2, policy_precision=16.0)
result = agent.step(0)
print(result.action, result.free_energy, result.explanation["why"])
state = agent.save()
agent2 = CategoricalAgent.from_json(state)
```

The learned path is unchanged when PyTorch is installed:

```python
from aice import AICE, AICEConfig
from aice.envs import make_env
from aice.agent import PolicyMode

env = make_env("tmaze", seed=0)
engine = AICE(env, AICEConfig(seed=0, latent_dim=12, planning_horizon=2))
engine.collect(280, mode=PolicyMode.RANDOM, start_seed=0)
engine.train_epochs(24)
agent = engine.make_agent(PolicyMode.ACTIVE_INFERENCE)
traj, stats = agent.rollout(seed=123)
```

## JSON model format (`aice.categorical.v1`)

One schema, loaded by both languages. Arrays are nested JSON lists of float64.

| Field | Shape | Meaning |
| --- | --- | --- |
| `state_factors` | `[{name, n}, ...]` | Hidden-state factors |
| `observation_modalities` | `[{name, n}, ...]` | Observation channels |
| `A[m]` | `(n_obs_m, n_s0, n_s1, ...)` | Likelihood \(P(o^m \mid s)\). Columns (axis 0) must sum to 1. |
| `B[f]` | `(n_sf, n_sf, n_uf)` | Transition \(P(s'_f \mid s_f, u_f)\). Axis 0 must sum to 1. Factors with `n_uf = 1` are not controlled. All controlled factors share one global action index. |
| `C[m]` | `(n_obs_m,)` | Log preferences over outcomes (higher is better) |
| `D[f]` | `(n_sf,)` | Initial belief \(P(s_f)\). Must sum to 1. |
| `E` | optional | Habits: length `n_actions` (prior over first actions) or length `n_policies` |
| `pA`, `pB`, `pD` | optional | Dirichlet counts for learning; same shapes as `A`, `B`, `D` |
| `action_costs` | optional `(n_actions,)` | Subtracted from pragmatic value each time that action is planned |

Invalid shapes or columns that do not sum to 1 (absolute tolerance `1e-5`) raise a clear error.

See `examples/tmaze.categorical.json` and `examples/orbital.categorical.json`.

## Equations the core uses

**State inference.** Mean-field fixed-point iteration that minimises variational free energy. With prior \(p(s)\) (either \(D\) or \(B_{u} q_{t-1}\)):

\[
q(s_f) \propto \exp\bigl( \mathbb{E}_{q_{\neq f}}[\log P(o\mid s)] + \log p(s_f) \bigr)
\]

\[
F = \mathrm{KL}(q(s)\,\|\,p(s)) - \mathbb{E}_q[\log P(o\mid s)]
\]

(product of marginals). One factor is exact Bayes.

**Policy evaluation.** Every action sequence of length `horizon` is scored when `n_actions ** horizon` fits in `max_policies` (default **256**). Over that cap AICE does **not** build the full `n^H` list. It keeps a set **balanced across first actions** (after masking): each allowed first action gets the same number of continuations (`max_policies // n_first`), always including the repeated-action policy for that action, with the rest drawn by a seeded sampler. First-action probabilities are the unweighted marginal of `q(π)` over that balanced set — not a sampling-weight correction. Leftover slots (`max_policies % n_first`) are unused so the counts stay equal.

For a policy \(\pi = (u_0,\ldots,u_{H-1})\), predicted states and observations are rolled out with \(q(s_{t+1}) = B_{u_t} q(s_t)\) and \(q(o) = A \cdot q(s)\). Negative expected free energy (higher better) is

\[
-G(\pi) = \underbrace{\mathbb{E}_{q(o\mid\pi)}[C(o)] - \mathrm{cost}(u)}_{\text{pragmatic}} + \underbrace{I(s;o)}_{\text{state info gain}} + \underbrace{I(\theta; o,s)}_{\text{param info gain, if learning}}
\]

Expected free energy returned as `efe` is \(G = -(-G)\). State information gain is \(H[q(o)] - \mathbb{E}_{q(s)}[H[P(o\mid s)]]\). Parameter information gain uses the SPM / pymdp `wnorm` Dirichlet term on `pA` / `pB` when learning is on.

**Action selection.** \(q(\pi) = \mathrm{softmax}(\gamma\,(-G) + \log E)\). First-action probabilities are the marginal of \(q(\pi)\). `action_temperature = 0` takes the argmax; otherwise the agent samples with a softmax at that temperature. The RNG is Mulberry32 so a seed is reproducible in both languages.

**Learning.** Dirichlet updates \(pA \leftarrow (1-\lambda)pA + \rho\, o \otimes q(s)\) (and likewise `pB`, `pD`), then renormalise to `A`, `B`, `D`. \(\rho\) is `learning_rate`, \(\lambda\) is `forget`.

Each `step` returns beliefs, scored policies with the three EFE parts, the chosen action, and an `explanation` record.

## Cross-language fixtures

`fixtures/categorical_v1.json` is the numeric contract. Python and TypeScript must match within **absolute tolerance `1e-8`** on:

- posterior beliefs and variational free energy
- expected free energy and its parts
- action probabilities after a T-maze step
- Dirichlet counts after one learning update
- Mulberry32 draws

Regenerate with `python scripts/generate_categorical_fixtures.py` (development only).

**Independent pymdp references.** `fixtures/pymdp_inferactively.json` is generated from **inferactively-pymdp 0.0.7.1** (`pymdp.maths`, `pymdp.Agent`), not from AICE. Both languages are tested against those values. **Deliberate difference:** that pymdp release softmaxes `C` then takes `log` for utility; AICE uses `C` as log preference. Tests convert with `log(softmax(C))` so the comparison is still meaningful. State information gain can differ at ~1e-7 because pymdp's `spm_MDP_G` floors likelihood entropy at `exp(-16)` while AICE uses `1e-16`. Observations and actions must be integers (floats such as `1.7` or `NaN` are rejected, not truncated).

Regenerate pymdp numbers with `python scripts/generate_pymdp_reference.py` when `inferactively-pymdp` is installed.

## Learned world model (Python + PyTorch)

Still the v0.1 loop: discrete latent states trained by variational free energy, online filtering, expected free energy planning on the synthetic T-maze and orbital POMDPs.

```bash
aice generate-synthetic --env tmaze --n 32 --out artifacts/tmaze.jsonl
aice generate-synthetic --env orbital --n 32 --out artifacts/orbital.jsonl --grok
aice train --env all --seed 0 --benchmark benchmarks/synthetic_v0_1.json
aice eval --env tmaze --checkpoint artifacts/aice.pt
```

`--grok` calls `https://api.x.ai/v1/chat/completions` when `XAI_API_KEY` is set. Without a key, generation uses a deterministic offline fallback.

### Synthetic environments

| Env | Hidden state | Epistemic action | Pragmatic action |
| --- | --- | --- | --- |
| `tmaze` | Which T-maze arm is rewarded | Visit the cue | Commit to an arm |
| `orbital` | Which subsystem is faulted (thermal, attitude, or power) | Read the diagnostic array | Commit to a repair bay |

### Verified synthetic benchmark (v0.1)

Measured in this repository on CPU with `aice train --env all --seed 0`. Figures are copied from `benchmarks/synthetic_v0_1.json` after that run (80 evaluation episodes per environment and policy). These numbers have not been re-measured for this release.

**Diagnostic T-maze** (training wall time 1.254 s, VFE 1.583 to 0.348):

| Policy | Success rate | Mean return | Cue-seek rate |
| --- | --- | --- | --- |
| Active inference | **1.0** | **1.0** | **1.0** |
| Random | 0.4375 | 0.0 | 0.2 |
| Myopic pragmatic | 0.4375 | -0.125 | 0.0 |

**Orbital diagnostic / fault isolation** (training wall time 3.255 s, VFE 1.760 to 0.326):

| Policy | Success rate | Mean return | Diagnostic-seek rate |
| --- | --- | --- | --- |
| Active inference | **0.6625** | **0.6625** | **1.0** |
| Random | 0.3375 | -0.3 | 0.175 |
| Myopic pragmatic | 0.3375 | -0.325 | 0.0 |

## Tests

```bash
pytest
npm install && npm run build && npm test
```

CI runs categorical tests **without** torch, then the full Python suite with CPU PyTorch, plus the Node tests. The runner image is Ubuntu 24.04.

## Known limits

- Categorical policies are enumerated when they fit in `max_policies` (default 256), otherwise pruned with equal first-action quotas. This is not a deep tree search over continuous actions.
- Mean-field beliefs ignore posterior correlations between factors.
- Learning is local Dirichlet updates, not a full Bayesian treatment of every parameter at every horizon.
- The learned PyTorch world model is a single latent chain, not the factorised JSON model. The two paths do not share parameters.
- A short random-data PyTorch fit does not give a stable success-rate unit test; CI checks that the learned EFE planner still seeks the cue. Reported success rates are the v0.1 benchmark, not that test.
- Not published to npm or PyPI. Install the TypeScript core from a GitHub commit.

## License

MIT. See `LICENSE`.

## Computational Phenotypes

AICE includes first-class `ComputationalPhenotype` specifications grounded in active-inference computational phenotyping (Schwartenbeck & Friston 2016; Friston et al. 2016). A phenotype parameterises an agent's planning horizon, policy precision (`gamma`), epistemic and pragmatic EFE weights, habit prior strength (`E`), and action temperature.

Five built-in presets are exported in both TypeScript and Python:

| Phenotype ID | Horizon | Policy Precision | Epistemic Weight | Pragmatic Weight | Habit Strength | Action Temp |
|---|---:|---:|---:|---:|---:|---:|
| `deliberative_planner` | 3 | 16.0 | 1.0 | 1.0 | 0.5 | 0.15 |
| `epistemic_explorer` | 2 | 8.0 | 2.2 | 0.65 | 0.2 | 0.45 |
| `habitual_executor` | 1 | 6.0 | 0.25 | 0.85 | 2.5 | 0.15 |
| `myopic_pragmatist` | 1 | 12.0 | 0.15 | 2.0 | 0.4 | 0.20 |
| `imprecise_agent` | 2 | 1.2 | 0.7 | 0.7 | 0.3 | 1.10 |

```ts
import { CategoricalAgent, phenotypeToAgentConfig, tmazeModel } from "aice";

const agent = new CategoricalAgent(
  tmazeModel(),
  phenotypeToAgentConfig("epistemic_explorer", { seed: 0 })
);
const result = agent.step(0);
```
