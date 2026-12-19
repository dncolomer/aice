# Observatory-K gameplay data plan

[Observatory-K](https://observatoryk.vercel.app) is a high-level orbital maintenance and diagnostic game set around a Dyson sphere. It is the first planned real-world interactive benchmark and gameplay data source for AICE after the synthetic v0.1 suite. The [Spawn waitlist](https://www.spawn.co/@unsys/observatory-k/play) opens for play on January 2, 2027.

This document is spoiler-free. It describes data collection, anonymization, and ingestion only. It does not describe puzzle solutions, story beats, or specific in-game diagnoses.

## Why Observatory-K

AICE v0.1 learns a generative world model and an Expected Free Energy policy on synthetic POMDPs where hidden state must be identified before a committed repair. Observatory-K is the matching interactive setting: players take diagnostic actions, read partial observations, and decide when to act pragmatically. Gameplay trajectories are a natural source of:

1. Observation streams for pre-training `p_theta(o_t | s_t)` and `p_theta(s_{t+1} | s_t, a_t)`.
2. Human timing and action order for calibrating epistemic versus pragmatic weights.
3. Outcome labels for benchmarking learned agents against human diagnostic behavior.

## Trajectory contract

Every episode, synthetic or human, is one JSON object per line using `aice.trajectory.v1` (`src/aice/data/schema.py`).

Required fields:

- `schema_version`: `aice.trajectory.v1`
- `env_name`: `observatory-k` for gameplay (synthetic envs use `tmaze` / `orbital`)
- `episode_id`: stable anonymous id, never a real username
- `seed`: session or map seed when available, else `0`
- `source`: `observatory-k`
- `steps[]`: `t`, `observation`, `action`, `reward`, `done`, optional `dt_ms`
- `success`: whether the episode reached a successful maintenance outcome
- `return_sum`: scalar return used for pragmatic evaluation

Optional fields used for Observatory-K:

- `agent_id`: hashed anonymous player id (see below)
- `dt_ms`: per-step latency, used as a proxy for deliberation / epistemic pause
- `metadata.phase`: coarse phase tag such as `survey`, `diagnose`, `repair` (no puzzle ids)
- `metadata.client`: `web` or `spawn`
- `hidden_context`: omitted for human data (unknown); allowed only on synthetic labels

Map observation and action vocabularies to integer indexes with a versioned codebook checked into `src/aice/data/` when the public API exists. Until then, keep codebook generation offline and never commit raw gameplay dumps.

## Collection

1. **Waitlist and consent.** Players joining via Spawn after January 2, 2027 opt in to anonymous research logging. No logging without consent.
2. **Client export.** The game client (or an export tool) writes JSONL with the schema above. Prefer event-level logs: observation payload, chosen action, timestamp, and terminal flag.
3. **Session boundaries.** One trajectory is one maintenance session from spawn-in to success, abort, or timeout.
4. **No spoilers in logs.** Do not store puzzle names, solution traces, narrative text, or screenshot OCR. Store only coded observations, actions, timings, and outcomes.

## Anonymization

- Hash player identifiers with a keyed HMAC; rotate the key out of the repository.
- Drop IP addresses, device ids, chat, and free-text.
- Quantize timestamps to 50 ms bins so `dt_ms` survives but clock fingerprinting is reduced.
- Reject trajectories that embed map names or quest titles in `notes` or `extra`.
- Publish only aggregate statistics in public benchmarks; keep raw JSONL in a restricted store.

## Ingestion into AICE

```text
JSONL (observatory-k)
        |  TrajectoryRecord.validate()
        v
ReplayBuffer.add_record(...)
        v
AICE.train_epochs()   # variational free energy on human + synthetic mix
        v
evaluate() vs human success / cue-seek proxies
```

Concrete uses:

1. **World-model pre-training.** Fine-tune the learned generative model on mixed batches of synthetic `orbital` rollouts and anonymized Observatory-K steps so `p_theta` captures longer diagnostic chains.
2. **Prior calibration.** Estimate epistemic versus pragmatic weights by matching predicted cue-seeking rates and `dt_ms` pauses to human histograms. Humans who inspect telemetry before repair are the reference for a high epistemic weight.
3. **Benchmark.** Report agent success, steps-to-repair, and diagnostic-action rate against the human aggregate, never against named players.

## Evaluation protocol (post-launch)

- Hold out a fraction of consenting sessions by hashed `episode_id`.
- Train on the complement plus synthetic data.
- Compare `active_inference`, `pragmatic`, and `random` on the holdout using the same metrics as `benchmarks/synthetic_v0_1.json`.
- Add a human baseline row: mean success and mean diagnostic-action rate.

## What v0.1 ships

- Schema and validator (`src/aice/data/schema.py`)
- Synthetic stand-ins (`tmaze`, `orbital`) with the same JSONL shape
- Optional Grok generator that must not emit Observatory-K spoilers
- This plan, linked from the README

Gameplay weights are not included in v0.1. They land after the Spawn launch and a consented export path.
