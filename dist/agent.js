"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.CategoricalAgent = void 0;
const math_js_1 = require("./math.js");
const infer_js_1 = require("./infer.js");
const model_js_1 = require("./model.js");
function resolveConfig(cfg = {}) {
    return {
        seed: cfg.seed ?? 0,
        horizon: cfg.horizon ?? 1,
        policyPrecision: cfg.policyPrecision ?? 16,
        actionTemperature: cfg.actionTemperature ?? 0,
        learning: cfg.learning ?? false,
        learningRate: cfg.learningRate ?? 1,
        forget: cfg.forget ?? 0,
        maxPolicies: cfg.maxPolicies ?? infer_js_1.DEFAULT_MAX_POLICIES,
        inferenceIterations: cfg.inferenceIterations ?? 16,
    };
}
class CategoricalAgent {
    constructor(model, config = {}) {
        this.prevQs = null;
        this.lastAction = null;
        this.started = false;
        this.t = 0;
        this.model = (0, model_js_1.copyModel)(model);
        this.config = resolveConfig(config);
        if (this.config.learning) {
            this.ensureDirichlet();
            (0, model_js_1.applyDirichletParams)(this.model);
        }
        this.rng = new math_js_1.Mulberry32(this.config.seed);
        this.beliefs = this.model.D.map((d) => d.slice());
    }
    ensureDirichlet() {
        if (!this.model.pA)
            this.model.pA = this.model.A.map((a) => a.clone());
        if (!this.model.pB)
            this.model.pB = this.model.B.map((b) => b.clone());
        if (!this.model.pD)
            this.model.pD = this.model.D.map((d) => d.slice());
    }
    reset() {
        if (this.model.pD) {
            this.beliefs = this.model.pD.map((p) => {
                let s = 0;
                for (let i = 0; i < p.length; i++)
                    s += p[i];
                return p.map((x) => x / s);
            });
            this.model.D = this.beliefs.map((q) => q.slice());
        }
        else {
            this.beliefs = this.model.D.map((d) => d.slice());
        }
        this.prevQs = null;
        this.lastAction = null;
        this.started = false;
        this.t = 0;
    }
    updateModel(patch) {
        const data = { ...(0, model_js_1.modelToDict)(this.model), ...patch };
        const beliefs = this.beliefs.map((q) => q.slice());
        const started = this.started;
        const prev = this.prevQs;
        const last = this.lastAction;
        const t = this.t;
        const rngState = this.rng.state;
        this.model = (0, model_js_1.modelFromDict)(data);
        this.beliefs = beliefs;
        this.started = started;
        this.prevQs = prev;
        this.lastAction = last;
        this.t = t;
        this.rng = new math_js_1.Mulberry32(0);
        this.rng.state = rngState;
    }
    step(observation, availableActions) {
        const obs = (0, infer_js_1.parseObservation)(observation, this.model.observationModalities.length);
        const prior = this.started && this.lastAction !== null
            ? (0, infer_js_1.expectedStates)(this.beliefs, this.model.B, this.lastAction)
            : this.model.D.map((d) => d.slice());
        const { qs, freeEnergy } = (0, infer_js_1.inferStates)(this.model, obs, prior, this.config.inferenceIterations);
        if (this.config.learning) {
            this.ensureDirichlet();
            (0, infer_js_1.learnDirichlet)(this.model, obs, qs, this.started ? this.beliefs : null, this.started ? this.lastAction : null, this.config.learningRate, this.config.forget);
        }
        const scores = (0, infer_js_1.scorePolicies)(this.model, qs, {
            horizon: this.config.horizon,
            maxPolicies: this.config.maxPolicies,
            seed: this.config.seed,
            learnParams: this.config.learning,
            availableActions: availableActions ?? null,
        });
        const e = (0, infer_js_1.policyPrior)(this.model, scores.map((s) => s.actions));
        const logits = new Float64Array(scores.length);
        for (let i = 0; i < scores.length; i++) {
            logits[i] = this.config.policyPrecision * scores[i].negEfe + Math.log(e[i] + 1e-16);
        }
        const qPi = (0, math_js_1.softmax)(logits);
        const nAct = (0, model_js_1.nActions)(this.model);
        const actionProbs = new Float64Array(nAct);
        scores.forEach((s, i) => {
            actionProbs[s.actions[0]] += qPi[i];
        });
        if (availableActions) {
            const allow = new Float64Array(nAct);
            for (const a of availableActions)
                allow[a] = 1;
            let z = 0;
            for (let i = 0; i < nAct; i++) {
                actionProbs[i] *= allow[i];
                z += actionProbs[i];
            }
            if (z <= 0)
                throw new model_js_1.ModelError("all available actions have probability 0");
            for (let i = 0; i < nAct; i++)
                actionProbs[i] /= z;
        }
        const temp = this.config.actionTemperature;
        let action;
        if (temp <= 0) {
            action = argmax(actionProbs);
        }
        else {
            const sampleLogits = new Float64Array(nAct);
            for (let i = 0; i < nAct; i++) {
                sampleLogits[i] = Math.log(actionProbs[i] + 1e-16) / temp;
            }
            action = this.rng.categorical((0, math_js_1.softmax)(sampleLogits));
        }
        const ranked = scores.slice().sort((a, b) => a.efe - b.efe);
        const best = ranked[0];
        const explanation = {
            chosen_action: action,
            selection: temp <= 0 ? "argmax_action_marginal" : "softmax_sample",
            best_policy: best.actions,
            best_policy_efe: best.efe,
            chosen_action_prob: actionProbs[action],
            free_energy: freeEnergy,
            pragmatic_value: best.pragmatic,
            state_info_gain: best.stateInfoGain,
            param_info_gain: best.paramInfoGain,
            policy_precision: this.config.policyPrecision,
            action_temperature: temp,
            n_policies: scores.length,
            max_policies: this.config.maxPolicies,
            horizon: this.config.horizon,
            why: `Action ${action} is the first step of policies with total posterior mass ${actionProbs[action].toFixed(4)}. The lowest-EFE policy is ${JSON.stringify(best.actions)} (EFE=${best.efe.toFixed(4)}: pragmatic=${best.pragmatic.toFixed(4)}, state IG=${best.stateInfoGain.toFixed(4)}, param IG=${best.paramInfoGain.toFixed(4)}).`,
        };
        this.prevQs = this.beliefs.map((q) => q.slice());
        this.beliefs = qs;
        this.lastAction = action;
        this.started = true;
        this.t += 1;
        return {
            action,
            beliefs: qs.map((q) => Array.from(q)),
            freeEnergy,
            policies: scores.map((s, i) => record(s, qPi[i])),
            qPi: Array.from(qPi),
            actionProbs: Array.from(actionProbs),
            explanation,
        };
    }
    toJSON() {
        return {
            schema: "aice.categorical.agent.v1",
            model: (0, model_js_1.modelToDict)(this.model),
            config: {
                seed: this.config.seed,
                horizon: this.config.horizon,
                policy_precision: this.config.policyPrecision,
                action_temperature: this.config.actionTemperature,
                learning: this.config.learning,
                learning_rate: this.config.learningRate,
                forget: this.config.forget,
                max_policies: this.config.maxPolicies,
                inference_iterations: this.config.inferenceIterations,
            },
            beliefs: this.beliefs.map((q) => Array.from(q)),
            last_action: this.lastAction,
            started: this.started,
            t: this.t,
            rng_state: this.rng.state,
        };
    }
    static fromJSON(payload) {
        const data = typeof payload === "string" ? JSON.parse(payload) : payload;
        const model = (0, model_js_1.modelFromDict)(data.model);
        const raw = data.config;
        const cfg = {
            seed: Number(raw.seed ?? raw.seed),
            horizon: Number(raw.horizon),
            policyPrecision: Number(raw.policyPrecision ?? raw.policy_precision),
            actionTemperature: Number(raw.actionTemperature ?? raw.action_temperature),
            learning: Boolean(raw.learning),
            learningRate: Number(raw.learningRate ?? raw.learning_rate),
            forget: Number(raw.forget),
            maxPolicies: Number(raw.maxPolicies ?? raw.max_policies),
            inferenceIterations: Number(raw.inferenceIterations ?? raw.inference_iterations),
        };
        const agent = new CategoricalAgent(model, cfg);
        agent.beliefs = data.beliefs.map((q) => Float64Array.from(q));
        agent.lastAction = (data.lastAction ?? data.last_action ?? null);
        agent.started = Boolean(data.started);
        agent.t = Number(data.t ?? 0);
        agent.rng = new math_js_1.Mulberry32(0);
        agent.rng.state = Number(data.rngState ?? data.rng_state ?? cfg.seed) >>> 0;
        return agent;
    }
}
exports.CategoricalAgent = CategoricalAgent;
function record(s, qPi) {
    return {
        actions: s.actions,
        efe: s.efe,
        negEfe: s.negEfe,
        pragmatic: s.pragmatic,
        stateInfoGain: s.stateInfoGain,
        paramInfoGain: s.paramInfoGain,
        actionCost: s.actionCost,
        qPi,
    };
}
function argmax(xs) {
    let i = 0;
    for (let k = 1; k < xs.length; k++) {
        if (xs[k] > xs[i])
            i = k;
    }
    return i;
}
