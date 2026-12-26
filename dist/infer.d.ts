import { Tensor } from "./math.js";
import { type CategoricalModel } from "./model.js";
export declare const DEFAULT_MAX_POLICIES = 256;
export declare function requireInt(value: unknown, name: string): number;
export declare function parseObservation(obs: number | number[], nModalities: number): number[];
export declare function factorAction(nControls: number[], action: number): number[];
export declare function expectedStates(qs: Float64Array[], B: Tensor[], action: number): Float64Array[];
export declare function expectedObs(qs: Float64Array[], A: Tensor[]): Float64Array[];
export declare function inferStates(model: CategoricalModel, observation: number | number[], prior: Float64Array[], numIter?: number): {
    qs: Float64Array[];
    freeEnergy: number;
};
export declare function stateInfoGain(qs: Float64Array[], A: Tensor[]): number;
export declare function expectedUtility(qo: Float64Array[], C: Float64Array[]): number;
export declare function paramInfoGainA(pA: Tensor[], qo: Float64Array[], qs: Float64Array[]): number;
export declare function paramInfoGainB(pB: Tensor[], qsNext: Float64Array[], qsPrev: Float64Array[], action: number): number;
export interface PolicyScore {
    actions: number[];
    efe: number;
    negEfe: number;
    pragmatic: number;
    stateInfoGain: number;
    paramInfoGain: number;
    actionCost: number;
}
export declare function enumeratePolicies(nAct: number, horizon: number, maxPolicies?: number, seed?: number, availableActions?: number[] | null): {
    policies: number[][];
    mode: "full" | "pruned";
};
export declare function scorePolicies(model: CategoricalModel, qs: Float64Array[], opts: {
    horizon: number;
    maxPolicies: number;
    seed: number;
    learnParams: boolean;
    availableActions: number[] | null;
    epistemicWeight?: number;
    pragmaticWeight?: number;
}): PolicyScore[];
export declare function policyPrior(model: CategoricalModel, policies: number[][]): Float64Array;
export declare function learnDirichlet(model: CategoricalModel, observation: number[], qs: Float64Array[], qsPrev: Float64Array[] | null, action: number | null, lr: number, forget: number): void;
