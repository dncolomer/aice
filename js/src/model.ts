import { Tensor, type Nested } from "./math.js";

export const SCHEMA = "aice.categorical.v1";
export const NORM_ATOL = 1e-5;

export class ModelError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ModelError";
  }
}

export interface Factor {
  name: string;
  n: number;
}

export interface CategoricalModel {
  stateFactors: Factor[];
  observationModalities: Factor[];
  A: Tensor[];
  B: Tensor[];
  C: Float64Array[];
  D: Float64Array[];
  E: Float64Array | null;
  pA: Tensor[] | null;
  pB: Tensor[] | null;
  pD: Float64Array[] | null;
  actionCosts: Float64Array | null;
}

export function nActions(model: CategoricalModel): number {
  const controlled = model.B.map((b) => b.shape[2]).filter((n) => n > 1);
  if (controlled.length === 0) return 1;
  const n = controlled[0];
  if (controlled.some((c) => c !== n)) {
    throw new ModelError(
      `controlled factors must share one action dimension, got ${model.B.map((b) => b.shape[2])}`
    );
  }
  return n;
}

function factorList(raw: unknown, kind: string): Factor[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new ModelError(`${kind} must be a non-empty list`);
  }
  return raw.map((item, i) => {
    if (item && typeof item === "object" && "n" in (item as object)) {
      const it = item as { name?: string; n: number };
      if (it.n < 1) throw new ModelError(`${kind}[${i}] n must be >= 1, got ${it.n}`);
      return { name: String(it.name ?? `${kind}_${i}`), n: it.n };
    }
    const n = Number(item);
    if (n < 1) throw new ModelError(`${kind}[${i}] n must be >= 1, got ${n}`);
    return { name: `${kind}_${i}`, n };
  });
}

function columnSums(t: Tensor): Float64Array {
  const n0 = t.shape[0];
  const rest = t.data.length / n0;
  const s = new Float64Array(rest);
  for (let i = 0; i < n0; i++) {
    for (let j = 0; j < rest; j++) s[j] += t.data[i * rest + j];
  }
  return s;
}

function checkNorm(t: Tensor, label: string): void {
  for (let i = 0; i < t.data.length; i++) {
    if (!Number.isFinite(t.data[i])) {
      throw new ModelError(`${label} contains non-finite values`);
    }
    if (t.data[i] < -1e-12) {
      throw new ModelError(`${label} contains negative entries`);
    }
  }
  const s = columnSums(t);
  let worst = 0;
  for (let j = 0; j < s.length; j++) {
    if (s[j] <= 0) throw new ModelError(`${label} has a column that sums to 0`);
    worst = Math.max(worst, Math.abs(s[j] - 1));
  }
  if (worst > NORM_ATOL) {
    throw new ModelError(
      `${label} columns must sum to 1 (max |sum-1|=${worst.toExponential(3)}, atol=${NORM_ATOL})`
    );
  }
}

export function normalizeColumns(t: Tensor): Tensor {
  const out = t.clone();
  const n0 = out.shape[0];
  const rest = out.data.length / n0;
  for (let j = 0; j < rest; j++) {
    let s = 0;
    for (let i = 0; i < n0; i++) s += out.data[i * rest + j];
    if (s <= 0) throw new ModelError("cannot normalise: a column sums to 0");
    for (let i = 0; i < n0; i++) out.data[i * rest + j] /= s;
  }
  return out;
}

export function validateModel(model: CategoricalModel): CategoricalModel {
  const sizes = model.stateFactors.map((f) => f.n);
  if (model.stateFactors.length < 1) throw new ModelError("need at least one hidden-state factor");
  if (model.observationModalities.length < 1) {
    throw new ModelError("need at least one observation modality");
  }
  if (model.A.length !== model.observationModalities.length) {
    throw new ModelError(
      `A has ${model.A.length} tensors, expected ${model.observationModalities.length} modalities`
    );
  }
  if (model.B.length !== model.stateFactors.length) {
    throw new ModelError(
      `B has ${model.B.length} tensors, expected ${model.stateFactors.length} factors`
    );
  }
  if (model.C.length !== model.observationModalities.length) {
    throw new ModelError(
      `C has ${model.C.length} vectors, expected ${model.observationModalities.length} modalities`
    );
  }
  if (model.D.length !== model.stateFactors.length) {
    throw new ModelError(
      `D has ${model.D.length} vectors, expected ${model.stateFactors.length} factors`
    );
  }
  model.A.forEach((A, m) => {
    const expected = [model.observationModalities[m].n, ...sizes];
    if (A.shape.join(",") !== expected.join(",")) {
      throw new ModelError(
        `A[${m}] (${model.observationModalities[m].name}) has shape (${A.shape}), expected (${expected}) (n_obs, then each state factor)`
      );
    }
    checkNorm(A, `A[${m}] (${model.observationModalities[m].name})`);
  });
  model.B.forEach((B, f) => {
    const n = model.stateFactors[f].n;
    if (B.shape.length !== 3 || B.shape[0] !== n || B.shape[1] !== n) {
      throw new ModelError(
        `B[${f}] (${model.stateFactors[f].name}) has shape (${B.shape}), expected (${n}, ${n}, n_controls) = (next, current, action)`
      );
    }
    checkNorm(B, `B[${f}] (${model.stateFactors[f].name})`);
  });
  model.C.forEach((C, m) => {
    if (C.length !== model.observationModalities[m].n) {
      throw new ModelError(
        `C[${m}] (${model.observationModalities[m].name}) has length ${C.length}, expected ${model.observationModalities[m].n}`
      );
    }
  });
  model.D.forEach((D, f) => {
    if (D.length !== model.stateFactors[f].n) {
      throw new ModelError(
        `D[${f}] (${model.stateFactors[f].name}) has length ${D.length}, expected ${model.stateFactors[f].n}`
      );
    }
    const t = new Tensor([D.length, 1], D);
    checkNorm(t, `D[${f}] (${model.stateFactors[f].name})`);
  });
  const na = nActions(model);
  if (model.actionCosts && model.actionCosts.length !== na) {
    throw new ModelError(
      `action_costs has length ${model.actionCosts.length}, expected ${na}`
    );
  }
  return model;
}

export interface ModelJson {
  schema?: string;
  state_factors: unknown;
  observation_modalities: unknown;
  A: Nested[];
  B: Nested[];
  C: Nested[];
  D: Nested[];
  E?: Nested;
  pA?: Nested[];
  pB?: Nested[];
  pD?: Nested[];
  action_costs?: number[];
}

export function modelFromDict(data: ModelJson): CategoricalModel {
  const schema = data.schema ?? SCHEMA;
  if (schema !== SCHEMA) {
    throw new ModelError(`unsupported schema ${JSON.stringify(schema)}; expected ${JSON.stringify(SCHEMA)}`);
  }
  const model: CategoricalModel = {
    stateFactors: factorList(data.state_factors, "state_factors"),
    observationModalities: factorList(data.observation_modalities, "observation_modalities"),
    A: data.A.map((x) => Tensor.fromNested(x)),
    B: data.B.map((x) => Tensor.fromNested(x)),
    C: data.C.map((x) => asFlat(x)),
    D: data.D.map((x) => asFlat(x)),
    E: data.E !== undefined ? asFlat(data.E) : null,
    pA: data.pA ? data.pA.map((x) => Tensor.fromNested(x)) : null,
    pB: data.pB ? data.pB.map((x) => Tensor.fromNested(x)) : null,
    pD: data.pD ? data.pD.map((x) => asFlat(x)) : null,
    actionCosts: data.action_costs ? Float64Array.from(data.action_costs) : null,
  };
  return validateModel(model);
}

function asFlat(x: Nested): Float64Array {
  const t = Tensor.fromNested(x);
  return t.data;
}

export function modelToDict(model: CategoricalModel): ModelJson {
  const payload: ModelJson = {
    schema: SCHEMA,
    state_factors: model.stateFactors,
    observation_modalities: model.observationModalities,
    A: model.A.map((t) => t.toNested()),
    B: model.B.map((t) => t.toNested()),
    C: model.C.map((v) => Array.from(v)),
    D: model.D.map((v) => Array.from(v)),
  };
  if (model.E) payload.E = Array.from(model.E);
  if (model.pA) payload.pA = model.pA.map((t) => t.toNested());
  if (model.pB) payload.pB = model.pB.map((t) => t.toNested());
  if (model.pD) payload.pD = model.pD.map((v) => Array.from(v));
  if (model.actionCosts) payload.action_costs = Array.from(model.actionCosts);
  return payload;
}

export function copyModel(model: CategoricalModel): CategoricalModel {
  return modelFromDict(modelToDict(model));
}

export function applyDirichletParams(model: CategoricalModel): CategoricalModel {
  if (model.pA) model.A = model.pA.map(normalizeColumns);
  if (model.pB) model.B = model.pB.map(normalizeColumns);
  if (model.pD) {
    model.D = model.pD.map((p) => {
      const t = normalizeColumns(new Tensor([p.length, 1], p));
      return t.data;
    });
  }
  return validateModel(model);
}

export function loadModel(source: string | ModelJson): CategoricalModel {
  if (typeof source === "string") {
    return modelFromDict(JSON.parse(source) as ModelJson);
  }
  return modelFromDict(source);
}
