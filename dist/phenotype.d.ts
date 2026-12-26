import type { AgentConfig } from "./agent.js";
/**
 * Built-in generic Active Inference / Free Energy Principle computational phenotypes.
 *
 * Grounded in computational phenotyping under active inference:
 * - Schwartenbeck & Friston (2016), Computational phenotyping in psychiatry
 * - Friston et al. (2016), Active inference and learning
 * - Friston et al. (2021), Sophisticated inference
 */
export type ComputationalPhenotypeId = "deliberative_planner" | "epistemic_explorer" | "habitual_executor" | "myopic_pragmatist" | "imprecise_agent";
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
export declare function validatePhenotype(p: ComputationalPhenotype): ComputationalPhenotype;
export declare function createPhenotype(spec: ComputationalPhenotypeInput): ComputationalPhenotype;
export declare const COMPUTATIONAL_PHENOTYPES: Readonly<Record<ComputationalPhenotypeId, ComputationalPhenotype>>;
export declare const COMPUTATIONAL_PHENOTYPE_IDS: readonly ComputationalPhenotypeId[];
export declare function isComputationalPhenotypeId(value: string): value is ComputationalPhenotypeId;
export declare function getPhenotype(id: string): ComputationalPhenotype;
export declare function listPhenotypes(): readonly ComputationalPhenotype[];
export declare function resolvePhenotype(spec: ComputationalPhenotype | ComputationalPhenotypeId | string): ComputationalPhenotype;
export declare function phenotypeToAgentConfig(phenotype: ComputationalPhenotype | ComputationalPhenotypeId | string, overrides?: Partial<AgentConfig>): AgentConfig;
