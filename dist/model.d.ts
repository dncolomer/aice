import { Tensor, type Nested } from "./math.js";
export declare const SCHEMA = "aice.categorical.v1";
export declare const NORM_ATOL = 0.00001;
export declare class ModelError extends Error {
    constructor(message: string);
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
export declare function nActions(model: CategoricalModel): number;
export declare function normalizeColumns(t: Tensor): Tensor;
export declare function validateModel(model: CategoricalModel): CategoricalModel;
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
export declare function modelFromDict(data: ModelJson): CategoricalModel;
export declare function modelToDict(model: CategoricalModel): ModelJson;
export declare function copyModel(model: CategoricalModel): CategoricalModel;
export declare function applyDirichletParams(model: CategoricalModel): CategoricalModel;
export declare function loadModel(source: string | ModelJson): CategoricalModel;
