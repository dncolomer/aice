import { Mulberry32 } from "./math.js";
import { type CategoricalModel, type ModelJson } from "./model.js";
export interface AgentConfig {
    seed?: number;
    horizon?: number;
    policyPrecision?: number;
    actionTemperature?: number;
    learning?: boolean;
    learningRate?: number;
    forget?: number;
    maxPolicies?: number;
    inferenceIterations?: number;
}
export interface ResolvedConfig {
    seed: number;
    horizon: number;
    policyPrecision: number;
    actionTemperature: number;
    learning: boolean;
    learningRate: number;
    forget: number;
    maxPolicies: number;
    inferenceIterations: number;
}
export interface PolicyRecord {
    actions: number[];
    efe: number;
    negEfe: number;
    pragmatic: number;
    stateInfoGain: number;
    paramInfoGain: number;
    actionCost: number;
    qPi: number;
}
export interface StepResult {
    action: number;
    beliefs: number[][];
    freeEnergy: number;
    policies: PolicyRecord[];
    qPi: number[];
    actionProbs: number[];
    explanation: Record<string, unknown>;
}
export declare class CategoricalAgent {
    model: CategoricalModel;
    config: ResolvedConfig;
    rng: Mulberry32;
    beliefs: Float64Array[];
    private prevQs;
    private lastAction;
    private started;
    t: number;
    constructor(model: CategoricalModel, config?: AgentConfig);
    private ensureDirichlet;
    reset(): void;
    updateModel(patch: Partial<ModelJson>): void;
    step(observation: number | number[], availableActions?: number[] | null): StepResult;
    toJSON(): Record<string, unknown>;
    static fromJSON(payload: string | Record<string, unknown>): CategoricalAgent;
}
