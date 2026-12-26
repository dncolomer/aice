"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.DEFAULT_MAX_POLICIES = void 0;
exports.requireInt = requireInt;
exports.parseObservation = parseObservation;
exports.factorAction = factorAction;
exports.expectedStates = expectedStates;
exports.expectedObs = expectedObs;
exports.inferStates = inferStates;
exports.stateInfoGain = stateInfoGain;
exports.expectedUtility = expectedUtility;
exports.paramInfoGainA = paramInfoGainA;
exports.paramInfoGainB = paramInfoGainB;
exports.enumeratePolicies = enumeratePolicies;
exports.scorePolicies = scorePolicies;
exports.policyPrior = policyPrior;
exports.learnDirichlet = learnDirichlet;
const math_js_1 = require("./math.js");
const model_js_1 = require("./model.js");
exports.DEFAULT_MAX_POLICIES = 256;
function requireInt(value, name) {
    if (typeof value !== "number" || !Number.isInteger(value)) {
        throw new model_js_1.ModelError(`${name} must be an integer, got ${String(value)}`);
    }
    return value;
}
function parseObservation(obs, nModalities) {
    if (typeof obs === "number") {
        requireInt(obs, "observation");
        if (nModalities !== 1) {
            throw new model_js_1.ModelError(`observation is a single index but the model has ${nModalities} modalities`);
        }
        return [obs];
    }
    if (!Array.isArray(obs)) {
        throw new model_js_1.ModelError(`observation must be an integer, got ${String(obs)}`);
    }
    const seq = obs.map((x, i) => requireInt(x, `observation[${i}]`));
    if (seq.length !== nModalities) {
        throw new model_js_1.ModelError(`observation has ${seq.length} entries, expected ${nModalities} modalities`);
    }
    return seq;
}
function factorAction(nControls, action) {
    action = requireInt(action, "action");
    return nControls.map((nU) => {
        if (nU <= 1)
            return 0;
        if (action < 0 || action >= nU) {
            throw new model_js_1.ModelError(`action ${action} is outside 0..${nU - 1}`);
        }
        return action;
    });
}
function sliceLast(t, u) {
    const last = t.shape[t.shape.length - 1];
    const leading = t.shape.slice(0, -1);
    const nLead = leading.reduce((a, b) => a * b, 1);
    const data = new Float64Array(nLead);
    for (let i = 0; i < nLead; i++)
        data[i] = t.data[i * last + u];
    return new math_js_1.Tensor(leading, data);
}
function matvec(m, q) {
    const rows = m.shape[0];
    const cols = m.shape[1];
    const out = new Float64Array(rows);
    for (let i = 0; i < rows; i++) {
        let acc = 0;
        const base = i * cols;
        for (let j = 0; j < cols; j++)
            acc += m.data[base + j] * q[j];
        out[i] = acc;
    }
    return out;
}
function expectedStates(qs, B, action) {
    const u = factorAction(B.map((b) => b.shape[2]), action);
    return B.map((b, f) => matvec(sliceLast(b, u[f]), qs[f]));
}
function expectedObs(qs, A) {
    return A.map((Am) => (0, math_js_1.factorDot)(Am, qs));
}
function inferStates(model, observation, prior, numIter = 16) {
    const obs = parseObservation(observation, model.observationModalities.length);
    obs.forEach((o, m) => {
        const n = model.observationModalities[m].n;
        if (o < 0 || o >= n) {
            throw new model_js_1.ModelError(`observation[${m}]=${o} is outside 0..${n - 1}`);
        }
    });
    const sizes = model.stateFactors.map((f) => f.n);
    const logLike = math_js_1.Tensor.zeros(sizes);
    for (let m = 0; m < model.A.length; m++) {
        const slice = model.A[m].slice0(obs[m]);
        for (let i = 0; i < logLike.data.length; i++) {
            logLike.data[i] += (0, math_js_1.logStable)(slice.data[i]);
        }
    }
    const qs = prior.map((p) => Float64Array.from(p));
    const lnPrior = prior.map((p) => {
        const v = new Float64Array(p.length);
        for (let i = 0; i < p.length; i++)
            v[i] = (0, math_js_1.logStable)(p[i]);
        return v;
    });
    const nIter = model.stateFactors.length === 1 ? 1 : Math.max(1, numIter);
    for (let it = 0; it < nIter; it++) {
        for (let f = 0; f < model.stateFactors.length; f++) {
            const msg = (0, math_js_1.contractExcept)(logLike, qs, f);
            const logits = new Float64Array(msg.length);
            for (let i = 0; i < msg.length; i++)
                logits[i] = msg[i] + lnPrior[f][i];
            qs[f] = Float64Array.from((0, math_js_1.softmax)(logits));
        }
    }
    let fe = 0;
    for (let f = 0; f < qs.length; f++) {
        for (let i = 0; i < qs[f].length; i++) {
            fe += qs[f][i] * ((0, math_js_1.logStable)(qs[f][i]) - lnPrior[f][i]);
        }
    }
    const acc = (0, math_js_1.factorDot)(logLike, qs);
    fe -= acc.length === 1 ? acc[0] : acc[0];
    return { qs, freeEnergy: fe };
}
function stateInfoGain(qs, A) {
    let ig = 0;
    for (const Am of A) {
        const qo = (0, math_js_1.factorDot)(Am, qs);
        const hQo = (0, math_js_1.entropy)(qo);
        const hA = math_js_1.Tensor.zeros(Am.shape.slice(1));
        const n0 = Am.shape[0];
        const rest = Am.data.length / n0;
        for (let j = 0; j < rest; j++) {
            let h = 0;
            for (let i = 0; i < n0; i++) {
                const p = Math.max(Am.data[i * rest + j], math_js_1.EPS);
                h -= p * Math.log(p);
            }
            hA.data[j] = h;
        }
        const avg = (0, math_js_1.factorDot)(hA, qs);
        ig += hQo - avg[0];
    }
    return ig;
}
function expectedUtility(qo, C) {
    let u = 0;
    for (let m = 0; m < qo.length; m++) {
        for (let i = 0; i < qo[m].length; i++)
            u += qo[m][i] * C[m][i];
    }
    return u;
}
function paramInfoGainA(pA, qo, qs) {
    let ig = 0;
    for (let m = 0; m < pA.length; m++) {
        const wa = (0, math_js_1.wnorm)(pA[m]);
        for (let i = 0; i < wa.data.length; i++) {
            if (pA[m].data[i] <= 0)
                wa.data[i] = 0;
        }
        const contracted = (0, math_js_1.factorDot)(wa, qs);
        for (let i = 0; i < qo[m].length; i++)
            ig -= qo[m][i] * contracted[i];
    }
    return ig;
}
function paramInfoGainB(pB, qsNext, qsPrev, action) {
    const u = factorAction(pB.map((b) => b.shape[2]), action);
    let ig = 0;
    for (let f = 0; f < pB.length; f++) {
        const sl = sliceLast(pB[f], u[f]);
        const wb = (0, math_js_1.wnorm)(sl);
        for (let i = 0; i < wb.data.length; i++) {
            if (sl.data[i] <= 0)
                wb.data[i] = 0;
        }
        const n = qsNext[f].length;
        for (let i = 0; i < n; i++) {
            let acc = 0;
            for (let j = 0; j < qsPrev[f].length; j++) {
                acc += wb.data[i * qsPrev[f].length + j] * qsPrev[f][j];
            }
            ig -= qsNext[f][i] * acc;
        }
    }
    return ig;
}
function powerExceeds(base, exp, cap) {
    if (cap < 0)
        return true;
    if (exp <= 0)
        return 1 > cap;
    let n = 1;
    for (let i = 0; i < exp; i++) {
        n *= base;
        if (n > cap)
            return true;
    }
    return false;
}
function sampleUniqueSuffixes(nAct, suffixLen, k, rng, reserved) {
    if (k <= 0)
        return [];
    if (suffixLen <= 0)
        return [[]];
    const out = [];
    const seen = new Set();
    if (reserved && reserved.length === suffixLen) {
        seen.add(reserved.join(","));
        out.push(reserved.slice());
    }
    while (out.length < k) {
        const seq = [];
        for (let i = 0; i < suffixLen; i++)
            seq.push(Math.floor(rng.random() * nAct));
        const key = seq.join(",");
        if (seen.has(key))
            continue;
        seen.add(key);
        out.push(seq);
    }
    return out;
}
function enumeratePolicies(nAct, horizon, maxPolicies = exports.DEFAULT_MAX_POLICIES, seed = 0, availableActions = null) {
    horizon = Math.max(1, requireInt(horizon, "horizon"));
    nAct = requireInt(nAct, "n_actions");
    if (nAct < 1)
        throw new model_js_1.ModelError("n_actions must be >= 1");
    let first;
    if (availableActions == null) {
        first = Array.from({ length: nAct }, (_, a) => a);
    }
    else {
        const uniq = new Set();
        for (const a of availableActions)
            uniq.add(requireInt(a, "available_actions"));
        first = Array.from(uniq).sort((a, b) => a - b);
        if (first.length === 0)
            throw new model_js_1.ModelError("available_actions is empty");
        for (const a of first) {
            if (a < 0 || a >= nAct) {
                throw new model_js_1.ModelError(`masked action ${a} is outside 0..${nAct - 1}`);
            }
        }
    }
    const nFirst = first.length;
    maxPolicies = Math.max(nFirst, requireInt(maxPolicies, "max_policies"));
    const suffixLen = horizon - 1;
    if (suffixLen === 0) {
        return { policies: first.map((a) => [a]), mode: "full" };
    }
    const perActionCap = Math.floor(maxPolicies / nFirst);
    if (!powerExceeds(nAct, suffixLen, perActionCap)) {
        const suffixCount = nAct ** suffixLen;
        if (nFirst * suffixCount <= maxPolicies) {
            const suffixes = [];
            const rec = (prefix) => {
                if (prefix.length === suffixLen) {
                    suffixes.push(prefix.slice());
                    return;
                }
                for (let a = 0; a < nAct; a++) {
                    prefix.push(a);
                    rec(prefix);
                    prefix.pop();
                }
            };
            rec([]);
            const policies = [];
            for (const a0 of first) {
                for (const suf of suffixes)
                    policies.push([a0, ...suf]);
            }
            return { policies, mode: "full" };
        }
    }
    const rng = new math_js_1.Mulberry32((seed ^ 0xa5a5a5a5) >>> 0);
    const quota = Math.max(1, Math.floor(maxPolicies / nFirst));
    const kept = [];
    for (const a0 of first) {
        const reserved = Array(suffixLen).fill(a0);
        const suffixes = sampleUniqueSuffixes(nAct, suffixLen, quota, rng, reserved);
        for (const suf of suffixes)
            kept.push([a0, ...suf]);
    }
    return { policies: kept, mode: "pruned" };
}
function scorePolicies(model, qs, opts) {
    const nAct = (0, model_js_1.nActions)(model);
    const { policies } = enumeratePolicies(nAct, opts.horizon, opts.maxPolicies, opts.seed, opts.availableActions);
    const costs = model.actionCosts ?? new Float64Array(nAct);
    return policies.map((pol) => {
        let q = qs.map((x) => Float64Array.from(x));
        let prag = 0;
        let igS = 0;
        let igP = 0;
        let costAcc = 0;
        for (const a of pol) {
            const qNext = expectedStates(q, model.B, a);
            const qo = expectedObs(qNext, model.A);
            prag += expectedUtility(qo, model.C);
            igS += stateInfoGain(qNext, model.A);
            if (opts.learnParams) {
                if (model.pA)
                    igP += paramInfoGainA(model.pA, qo, qNext);
                if (model.pB)
                    igP += paramInfoGainB(model.pB, qNext, q, a);
            }
            costAcc += costs[a];
            q = qNext;
        }
        const pragNet = prag - costAcc;
        const wPrag = opts.pragmaticWeight ?? 1;
        const wEpist = opts.epistemicWeight ?? 1;
        const negEfe = wPrag * pragNet + wEpist * (igS + igP);
        return {
            actions: pol.slice(),
            efe: -negEfe,
            negEfe,
            pragmatic: pragNet,
            stateInfoGain: igS,
            paramInfoGain: igP,
            actionCost: costAcc,
        };
    });
}
function policyPrior(model, policies) {
    const n = policies.length;
    const out = new Float64Array(n);
    if (!model.E) {
        out.fill(1 / n);
        return out;
    }
    const e = model.E;
    if (e.length === n) {
        let s = 0;
        for (let i = 0; i < n; i++) {
            out[i] = Math.max(e[i], 0);
            s += out[i];
        }
        if (s <= 0) {
            out.fill(1 / n);
            return out;
        }
        for (let i = 0; i < n; i++)
            out[i] /= s;
        return out;
    }
    if (e.length === (0, model_js_1.nActions)(model)) {
        let s = 0;
        for (let i = 0; i < n; i++) {
            out[i] = Math.max(e[policies[i][0]], 0);
            s += out[i];
        }
        if (s <= 0) {
            out.fill(1 / n);
            return out;
        }
        for (let i = 0; i < n; i++)
            out[i] /= s;
        return out;
    }
    throw new model_js_1.ModelError(`E has length ${e.length}; expected ${n} policies or ${(0, model_js_1.nActions)(model)} actions`);
}
function learnDirichlet(model, observation, qs, qsPrev, action, lr, forget) {
    if (lr < 0)
        throw new model_js_1.ModelError("learning_rate must be >= 0");
    if (forget < 0 || forget > 1)
        throw new model_js_1.ModelError("forget must be in [0, 1]");
    const obs = parseObservation(observation, model.observationModalities.length);
    if (model.pA) {
        for (let m = 0; m < obs.length; m++) {
            const one = new Float64Array(model.observationModalities[m].n);
            one[obs[m]] = 1;
            const joint = (0, math_js_1.outerProduct)(qs);
            const delta = math_js_1.Tensor.zeros(model.pA[m].shape);
            const rest = joint.data.length;
            for (let i = 0; i < one.length; i++) {
                for (let j = 0; j < rest; j++) {
                    delta.data[i * rest + j] = one[i] * joint.data[j];
                }
            }
            if (forget > 0) {
                for (let i = 0; i < model.pA[m].data.length; i++) {
                    model.pA[m].data[i] *= 1 - forget;
                }
            }
            for (let i = 0; i < model.pA[m].data.length; i++) {
                model.pA[m].data[i] += lr * delta.data[i];
            }
        }
        model.A = model.pA.map(model_js_1.normalizeColumns);
    }
    if (model.pD && qsPrev === null) {
        for (let f = 0; f < qs.length; f++) {
            if (forget > 0) {
                for (let i = 0; i < model.pD[f].length; i++)
                    model.pD[f][i] *= 1 - forget;
            }
            for (let i = 0; i < qs[f].length; i++)
                model.pD[f][i] += lr * qs[f][i];
            let s = 0;
            for (let i = 0; i < model.pD[f].length; i++)
                s += model.pD[f][i];
            model.D[f] = model.pD[f].map((x) => x / s);
        }
    }
    if (model.pB && qsPrev && action !== null) {
        const u = factorAction(model.B.map((b) => b.shape[2]), action);
        for (let f = 0; f < u.length; f++) {
            const sl = sliceLast(model.pB[f], u[f]);
            const nNext = qs[f].length;
            const nPrev = qsPrev[f].length;
            if (forget > 0) {
                for (let i = 0; i < sl.data.length; i++)
                    sl.data[i] *= 1 - forget;
            }
            for (let i = 0; i < nNext; i++) {
                for (let j = 0; j < nPrev; j++) {
                    sl.data[i * nPrev + j] += lr * qs[f][i] * qsPrev[f][j];
                }
            }
            const last = model.pB[f].shape[2];
            const nLead = sl.data.length;
            for (let i = 0; i < nLead; i++) {
                model.pB[f].data[i * last + u[f]] = sl.data[i];
            }
        }
        model.B = model.pB.map(model_js_1.normalizeColumns);
    }
}
