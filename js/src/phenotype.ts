import { ModelError } from "./model.js";
import type { AgentConfig } from "./agent.js";

/**
 * Built-in generic Active Inference / Free Energy Principle computational phenotypes.
 *
 * Grounded in computational phenotyping under active inference:
 * - Schwartenbeck & Friston (2016), Computational phenotyping in psychiatry
 * - Friston et al. (2016), Active inference and learning
 * - Friston et al. (2021), Sophisticated inference
 */
export type ComputationalPhenotypeId =
  | "deliberative_planner"
  | "epistemic_explorer"
  | "habitual_executor"
  | "myopic_pragmatist"
  | "imprecise_agent";

export interface ComputationalPhenotype {
  /** Stable identifier for the phenotype. */
  readonly id: string;
  /** Human-readable display name. */
  readonly name: string;
  /** Short Active Inference / Free Energy Principle description. */
  readonly description: string;
  /** Planning depth (number of future steps evaluated per policy, integer >= 1). */
  readonly horizon: number;
  /** Policy precision (inverse temperature gamma > 0 on expected free energy). */
  readonly policyPrecision: number;
  /** Weight (>= 0) on epistemic value (expected state and parameter information gain). */
  readonly epistemicWeight: number;
  /** Weight (>= 0) on pragmatic value (expected utility minus action cost). */
  readonly pragmaticWeight: number;
  /** Weight (>= 0) on the log habit prior ln E(pi) in the policy posterior. */
  readonly habitPriorStrength: number;
  /** Action-selection softmax temperature (>= 0; 0 = deterministic argmax). */
  readonly actionTemperature: number;
  /** Optional variational belief-update iteration count (integer >= 1). */
  readonly inferenceIterations?: number;
}

export interface ComputationalPhenotypeInput {
  id: string;
  name?: string;
  description?: string;
  horizon: number;
  policyPrecision: number;
  epistemicWeight: number;
  pragmaticWeight: number;
  habitPriorStrength: number;
  actionTemperature: number;
  inferenceIterations?: number;
}

function assertFiniteNonNeg(value: number, name: string): void {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new ModelError(`${name} must be a finite number >= 0, got ${String(value)}`);
  }
}

export function validatePhenotype(p: ComputationalPhenotype): ComputationalPhenotype {
  if (typeof p.id !== "string" || p.id.trim().length === 0) {
    throw new ModelError("phenotype id must be a non-empty string");
  }
  if (!Number.isInteger(p.horizon) || p.horizon < 1) {
    throw new ModelError(`horizon must be an integer >= 1, got ${String(p.horizon)}`);
  }
  if (typeof p.policyPrecision !== "number" || !Number.isFinite(p.policyPrecision) || p.policyPrecision <= 0) {
    throw new ModelError(`policyPrecision must be a finite number > 0, got ${String(p.policyPrecision)}`);
  }
  assertFiniteNonNeg(p.epistemicWeight, "epistemicWeight");
  assertFiniteNonNeg(p.pragmaticWeight, "pragmaticWeight");
  assertFiniteNonNeg(p.habitPriorStrength, "habitPriorStrength");
  assertFiniteNonNeg(p.actionTemperature, "actionTemperature");
  if (p.inferenceIterations !== undefined) {
    if (!Number.isInteger(p.inferenceIterations) || p.inferenceIterations < 1) {
      throw new ModelError(
        `inferenceIterations must be an integer >= 1, got ${String(p.inferenceIterations)}`
      );
    }
  }
  return p;
}

export function createPhenotype(spec: ComputationalPhenotypeInput): ComputationalPhenotype {
  const built: ComputationalPhenotype = {
    id: spec.id.trim(),
    name: spec.name?.trim() || spec.id.trim(),
    description: spec.description?.trim() || "",
    horizon: spec.horizon,
    policyPrecision: spec.policyPrecision,
    epistemicWeight: spec.epistemicWeight,
    pragmaticWeight: spec.pragmaticWeight,
    habitPriorStrength: spec.habitPriorStrength,
    actionTemperature: spec.actionTemperature,
    ...(spec.inferenceIterations !== undefined
      ? { inferenceIterations: spec.inferenceIterations }
      : {}),
  };
  return Object.freeze(validatePhenotype(built));
}

export const COMPUTATIONAL_PHENOTYPES: Readonly<
  Record<ComputationalPhenotypeId, ComputationalPhenotype>
> = Object.freeze({
  deliberative_planner: createPhenotype({
    id: "deliberative_planner",
    name: "Deliberative Planner",
    description:
      "Deep multi-step planning horizon with balanced epistemic and pragmatic value, high policy precision, and restrained habit influence.",
    horizon: 3,
    policyPrecision: 16.0,
    epistemicWeight: 1.0,
    pragmaticWeight: 1.0,
    habitPriorStrength: 0.5,
    actionTemperature: 0.15,
    inferenceIterations: 16,
  }),
  epistemic_explorer: createPhenotype({
    id: "epistemic_explorer",
    name: "Epistemic Explorer",
    description:
      "High epistemic weight favoring uncertainty reduction and information-seeking policies over immediate utility.",
    horizon: 2,
    policyPrecision: 8.0,
    epistemicWeight: 2.2,
    pragmaticWeight: 0.65,
    habitPriorStrength: 0.2,
    actionTemperature: 0.45,
    inferenceIterations: 16,
  }),
  habitual_executor: createPhenotype({
    id: "habitual_executor",
    name: "Habitual Executor",
    description:
      "Strong habit prior E(pi) with shallow deliberation and low epistemic drive, favoring familiar action sequences.",
    horizon: 1,
    policyPrecision: 6.0,
    epistemicWeight: 0.25,
    pragmaticWeight: 0.85,
    habitPriorStrength: 2.5,
    actionTemperature: 0.15,
    inferenceIterations: 8,
  }),
  myopic_pragmatist: createPhenotype({
    id: "myopic_pragmatist",
    name: "Myopic Pragmatist",
    description:
      "Short planning horizon dominated by immediate pragmatic utility with minimal epistemic weight.",
    horizon: 1,
    policyPrecision: 12.0,
    epistemicWeight: 0.15,
    pragmaticWeight: 2.0,
    habitPriorStrength: 0.4,
    actionTemperature: 0.2,
    inferenceIterations: 12,
  }),
  imprecise_agent: createPhenotype({
    id: "imprecise_agent",
    name: "Imprecise Agent",
    description:
      "Low policy precision gamma and high action temperature yielding diffuse policy posteriors and high-variance behavior.",
    horizon: 2,
    policyPrecision: 1.2,
    epistemicWeight: 0.7,
    pragmaticWeight: 0.7,
    habitPriorStrength: 0.3,
    actionTemperature: 1.1,
    inferenceIterations: 8,
  }),
});

export const COMPUTATIONAL_PHENOTYPE_IDS: readonly ComputationalPhenotypeId[] = Object.freeze([
  "deliberative_planner",
  "epistemic_explorer",
  "habitual_executor",
  "myopic_pragmatist",
  "imprecise_agent",
]);

export function isComputationalPhenotypeId(value: string): value is ComputationalPhenotypeId {
  return Object.prototype.hasOwnProperty.call(COMPUTATIONAL_PHENOTYPES, value);
}

export function getPhenotype(id: string): ComputationalPhenotype {
  if (!isComputationalPhenotypeId(id)) {
    throw new ModelError(
      `unknown computational phenotype ${JSON.stringify(id)}; expected one of ${COMPUTATIONAL_PHENOTYPE_IDS.join(", ")}`
    );
  }
  return COMPUTATIONAL_PHENOTYPES[id];
}

export function listPhenotypes(): readonly ComputationalPhenotype[] {
  return COMPUTATIONAL_PHENOTYPE_IDS.map((id) => COMPUTATIONAL_PHENOTYPES[id]);
}

export function resolvePhenotype(
  spec: ComputationalPhenotype | ComputationalPhenotypeId | string
): ComputationalPhenotype {
  if (typeof spec === "string") return getPhenotype(spec);
  return validatePhenotype(spec);
}

export function phenotypeToAgentConfig(
  phenotype: ComputationalPhenotype | ComputationalPhenotypeId | string,
  overrides: Partial<AgentConfig> = {}
): AgentConfig {
  const p = resolvePhenotype(phenotype);
  return {
    horizon: p.horizon,
    policyPrecision: p.policyPrecision,
    epistemicWeight: p.epistemicWeight,
    pragmaticWeight: p.pragmaticWeight,
    habitPriorStrength: p.habitPriorStrength,
    actionTemperature: p.actionTemperature,
    ...(p.inferenceIterations !== undefined
      ? { inferenceIterations: p.inferenceIterations }
      : {}),
    ...overrides,
    phenotype: p,
  };
}
