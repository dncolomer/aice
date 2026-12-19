# AICE

Active Inference Cognitive Engine: an open-source Python package that **learns** a generative world model by minimizing variational free energy, infers beliefs online, and selects actions with Expected Free Energy (epistemic plus pragmatic value).

v0.1 is CPU-only PyTorch, reproducible with fixed seeds, and trains on a laptop CPU in a few seconds (well under a minute).

## Architecture

1. **Learned generative world model.** Discrete latent states with trained parameters, not hardcoded tables:
   - observation likelihood `p_theta(o_t | s_t)`
   - action-conditioned transition `p_theta(s_{t+1} | s_t, a_t)`
   - amortized recognition model `q_phi(s_t | o_t, s_{t-1}, a_{t-1})`
   trained by variational free energy (reconstruction NLL plus a KL complexity term).
2. **Online variational belief inference.** Each new observation updates `q(s_t)` from the learned transition prior and Bayes rule under `p_theta(o_t | s_t)`.
3. **Expected Free Energy policy selection.** Actions are scored with
   - **epistemic value**: expected information gain (reduction in latent entropy after an imagined observation)
   - **pragmatic value**: expected preference `C(o)` over observations
   with configurable weights and a planning horizon that branches on imagined observations so a diagnostic act can be followed by a context-specific repair.
4. **Closed-loop learned agent.** Random exploratory rollouts fill a replay buffer, the world model is trained by VFE, the EFE policy is rolled out, and evaluation compares active inference against random and myopic pragmatic-only baselines.

No environment transition matrix is copied into the agent. Dynamics are learned from trajectories.

## Install

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Python 3.10+ is enough.

## CLI and API

```bash
aice generate-synthetic --env tmaze --n 32 --out artifacts/tmaze.jsonl
aice generate-synthetic --env orbital --n 32 --out artifacts/orbital.jsonl --grok
aice train --env all --seed 0 --benchmark benchmarks/synthetic_v0_1.json
aice eval --env tmaze --checkpoint artifacts/aice.pt
```

`--grok` calls `https://api.x.ai/v1/chat/completions` when `XAI_API_KEY` is set. Without a key, generation uses a deterministic offline fallback so tests and training work fully offline.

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

## Synthetic environments

| Env | Hidden state | Epistemic action | Pragmatic action |
| --- | --- | --- | --- |
| `tmaze` | Which T-maze arm is rewarded | Visit the cue | Commit to an arm |
| `orbital` | Which subsystem is faulted (thermal, attitude, or power) | Read the diagnostic array | Commit to a repair bay |

Both are partially observable. Blind arm choice or blind repair is a guess. Cue-seeking then a context-specific act is the informative policy.

## Verified synthetic benchmark (v0.1)

Measured in this repository on CPU with `aice train --env all --seed 0`. Figures are copied from `benchmarks/synthetic_v0_1.json` after that run (80 evaluation episodes per environment and policy).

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

The learned EFE agent always takes the epistemic diagnostic action first. That is why it beats a myopic pragmatic policy that gambles on a repair/arm without reading the cue. On the T-maze it then commits to the correct arm every evaluated episode. On the orbital task it still more than doubles random success while always isolating telemetry first.

## Observatory-K

[Observatory-K](https://observatoryk.vercel.app) is a high-level orbital maintenance / diagnostic game around a Dyson sphere. It is the first planned real-world interactive benchmark and gameplay data source for AICE beyond synthetic POMDPs. Play opens on the [Spawn waitlist](https://www.spawn.co/@unsys/observatory-k/play) on January 2, 2027.

See [docs/OBSERVATORY_K_DATA_PLAN.md](docs/OBSERVATORY_K_DATA_PLAN.md) for the spoiler-free plan to collect, anonymize, and ingest gameplay trajectories (observation streams, diagnostic actions, step timings, outcomes) into the typed JSONL schema in `src/aice/data/schema.py`.

## Tests

```bash
pytest
```

## License

MIT. See `LICENSE`.
