"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.COMPUTATIONAL_PHENOTYPE_IDS = exports.COMPUTATIONAL_PHENOTYPES = void 0;
exports.validatePhenotype = validatePhenotype;
exports.createPhenotype = createPhenotype;
exports.isComputationalPhenotypeId = isComputationalPhenotypeId;
exports.getPhenotype = getPhenotype;
exports.listPhenotypes = listPhenotypes;
exports.resolvePhenotype = resolvePhenotype;
exports.phenotypeToAgentConfig = phenotypeToAgentConfig;
const model_js_1 = require("./model.js");
function assertFiniteNonNeg(value, name) {
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
        throw new model_js_1.ModelError(`${name} must be a finite number >= 0, got ${String(value)}`);
    }
}
function validatePhenotype(p) {
    if (typeof p.id !== "string" || p.id.trim().length === 0) {
        throw new model_js_1.ModelError("phenotype id must be a non-empty string");
    }
    if (!Number.isInteger(p.horizon) || p.horizon < 1) {
        throw new model_js_1.ModelError(`horizon must be an integer >= 1, got ${String(p.horizon)}`);
    }
    if (typeof p.policyPrecision !== "number" || !Number.isFinite(p.policyPrecision) || p.policyPrecision <= 0) {
        throw new model_js_1.ModelError(`policyPrecision must be a finite number > 0, got ${String(p.policyPrecision)}`);
    }
    assertFiniteNonNeg(p.epistemicWeight, "epistemicWeight");
    assertFiniteNonNeg(p.pragmaticWeight, "pragmaticWeight");
    assertFiniteNonNeg(p.habitPriorStrength, "habitPriorStrength");
    assertFiniteNonNeg(p.actionTemperature, "actionTemperature");
    if (p.inferenceIterations !== undefined) {
        if (!Number.isInteger(p.inferenceIterations) || p.inferenceIterations < 1) {
            throw new model_js_1.ModelError(`inferenceIterations must be an integer >= 1, got ${String(p.inferenceIterations)}`);
        }
    }
    return p;
}
function createPhenotype(spec) {
    const built = {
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
exports.COMPUTATIONAL_PHENOTYPES = Object.freeze({
    deliberative_planner: createPhenotype({
        id: "deliberative_planner",
        name: "Deliberative Planner",
        description: "Deep multi-step planning horizon with balanced epistemic and pragmatic value, high policy precision, and restrained habit influence.",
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
        description: "High epistemic weight favoring uncertainty reduction and information-seeking policies over immediate utility.",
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
        description: "Strong habit prior E(pi) with shallow deliberation and low epistemic drive, favoring familiar action sequences.",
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
        description: "Short planning horizon dominated by immediate pragmatic utility with minimal epistemic weight.",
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
        description: "Low policy precision gamma and high action temperature yielding diffuse policy posteriors and high-variance behavior.",
        horizon: 2,
        policyPrecision: 1.2,
        epistemicWeight: 0.7,
        pragmaticWeight: 0.7,
        habitPriorStrength: 0.3,
        actionTemperature: 1.1,
        inferenceIterations: 8,
    }),
});
exports.COMPUTATIONAL_PHENOTYPE_IDS = Object.freeze([
    "deliberative_planner",
    "epistemic_explorer",
    "habitual_executor",
    "myopic_pragmatist",
    "imprecise_agent",
]);
function isComputationalPhenotypeId(value) {
    return Object.prototype.hasOwnProperty.call(exports.COMPUTATIONAL_PHENOTYPES, value);
}
function getPhenotype(id) {
    if (!isComputationalPhenotypeId(id)) {
        throw new model_js_1.ModelError(`unknown computational phenotype ${JSON.stringify(id)}; expected one of ${exports.COMPUTATIONAL_PHENOTYPE_IDS.join(", ")}`);
    }
    return exports.COMPUTATIONAL_PHENOTYPES[id];
}
function listPhenotypes() {
    return exports.COMPUTATIONAL_PHENOTYPE_IDS.map((id) => exports.COMPUTATIONAL_PHENOTYPES[id]);
}
function resolvePhenotype(spec) {
    if (typeof spec === "string")
        return getPhenotype(spec);
    return validatePhenotype(spec);
}
function phenotypeToAgentConfig(phenotype, overrides = {}) {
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
