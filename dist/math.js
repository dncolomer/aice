"use strict";
/** Float64 helpers matching the Python core. */
Object.defineProperty(exports, "__esModule", { value: true });
exports.Mulberry32 = exports.Tensor = exports.EPS = void 0;
exports.asVec = asVec;
exports.softmax = softmax;
exports.logStable = logStable;
exports.entropy = entropy;
exports.factorDot = factorDot;
exports.contractExcept = contractExcept;
exports.outerProduct = outerProduct;
exports.wnorm = wnorm;
exports.EPS = 1e-16;
class Tensor {
    constructor(shape, data) {
        this.shape = shape.slice();
        const n = shape.reduce((a, b) => a * b, 1);
        this.data = data
            ? data instanceof Float64Array
                ? data
                : Float64Array.from(data)
            : new Float64Array(n);
        if (this.data.length !== n) {
            throw new Error(`data length ${this.data.length} != ${n}`);
        }
    }
    clone() {
        return new Tensor(this.shape, this.data.slice());
    }
    get size() {
        return this.data.length;
    }
    index(idx) {
        let off = 0;
        for (let i = 0; i < this.shape.length; i++) {
            off = off * this.shape[i] + idx[i];
        }
        return off;
    }
    at(idx) {
        return this.data[this.index(idx)];
    }
    setAt(idx, value) {
        this.data[this.index(idx)] = value;
    }
    slice0(i) {
        const rest = this.shape.slice(1);
        const stride = rest.reduce((a, b) => a * b, 1);
        return new Tensor(rest, this.data.slice(i * stride, (i + 1) * stride));
    }
    toNested() {
        return nest(this.data, this.shape);
    }
    static fromNested(x) {
        const shape = [];
        let cur = x;
        while (Array.isArray(cur)) {
            shape.push(cur.length);
            cur = cur[0];
        }
        const data = new Float64Array(shape.reduce((a, b) => a * b, 1));
        fillFlat(x, data, 0);
        return new Tensor(shape, data);
    }
    static vector(xs) {
        return new Tensor([xs.length], Float64Array.from(xs));
    }
    static zeros(shape) {
        return new Tensor(shape);
    }
}
exports.Tensor = Tensor;
function fillFlat(x, out, offset) {
    if (typeof x === "number") {
        out[offset] = x;
        return offset + 1;
    }
    for (const child of x) {
        offset = fillFlat(child, out, offset);
    }
    return offset;
}
function nest(data, shape, offset = 0) {
    if (shape.length === 0) {
        return data[offset];
    }
    if (shape.length === 1) {
        return Array.from(data.subarray(offset, offset + shape[0]));
    }
    const stride = shape.slice(1).reduce((a, b) => a * b, 1);
    const out = [];
    for (let i = 0; i < shape[0]; i++) {
        out.push(nest(data, shape.slice(1), offset + i * stride));
    }
    return out;
}
function asVec(x) {
    if (x instanceof Tensor) {
        return x.data;
    }
    return x instanceof Float64Array ? x : Float64Array.from(x);
}
function softmax(x) {
    let max = -Infinity;
    for (let i = 0; i < x.length; i++) {
        if (x[i] > max)
            max = x[i];
    }
    const e = new Float64Array(x.length);
    let s = 0;
    for (let i = 0; i < x.length; i++) {
        e[i] = Math.exp(x[i] - max);
        s += e[i];
    }
    for (let i = 0; i < e.length; i++)
        e[i] /= s;
    return e;
}
function logStable(x) {
    return Math.log(x + exports.EPS);
}
function entropy(p) {
    let h = 0;
    for (let i = 0; i < p.length; i++) {
        const q = Math.max(p[i], exports.EPS);
        h -= q * Math.log(q);
    }
    return h;
}
function factorDot(tensor, qs) {
    let out = tensor.clone();
    for (let k = qs.length - 1; k >= 0; k--) {
        out = tensordotLast(out, qs[k]);
    }
    if (out.shape.length === 0) {
        return Float64Array.from([out.data[0]]);
    }
    return out.data;
}
function tensordotLast(t, q) {
    const last = t.shape[t.shape.length - 1];
    if (last !== q.length) {
        throw new Error(`tensordot size mismatch ${last} vs ${q.length}`);
    }
    const leading = t.shape.slice(0, -1);
    const nLead = leading.reduce((a, b) => a * b, 1);
    const data = new Float64Array(nLead);
    for (let i = 0; i < nLead; i++) {
        let acc = 0;
        const base = i * last;
        for (let j = 0; j < last; j++)
            acc += t.data[base + j] * q[j];
        data[i] = acc;
    }
    return new Tensor(leading.length ? leading : [], data);
}
function contractExcept(tensor, qs, keep) {
    if (tensor.shape.length !== qs.length) {
        throw new Error("contractExcept: rank must equal number of factors");
    }
    const keepN = tensor.shape[keep];
    const out = new Float64Array(keepN);
    const idx = new Array(tensor.shape.length).fill(0);
    const walk = (dim) => {
        if (dim === tensor.shape.length) {
            let w = 1;
            for (let f = 0; f < qs.length; f++) {
                if (f !== keep)
                    w *= qs[f][idx[f]];
            }
            out[idx[keep]] += tensor.at(idx) * w;
            return;
        }
        for (let i = 0; i < tensor.shape[dim]; i++) {
            idx[dim] = i;
            walk(dim + 1);
        }
    };
    walk(0);
    return out;
}
function outerProduct(vectors) {
    const shape = vectors.map((v) => v.length);
    const t = Tensor.zeros(shape);
    const idx = new Array(shape.length).fill(0);
    const walk = (dim) => {
        if (dim === shape.length) {
            let p = 1;
            for (let i = 0; i < vectors.length; i++)
                p *= vectors[i][idx[i]];
            t.setAt(idx, p);
            return;
        }
        for (let i = 0; i < shape[dim]; i++) {
            idx[dim] = i;
            walk(dim + 1);
        }
    };
    walk(0);
    return t;
}
function wnorm(counts) {
    const a = counts.clone();
    for (let i = 0; i < a.data.length; i++)
        a.data[i] += exports.EPS;
    const n0 = a.shape[0];
    const rest = a.data.length / n0;
    const out = Tensor.zeros(a.shape);
    for (let j = 0; j < rest; j++) {
        let sum = 0;
        for (let i = 0; i < n0; i++)
            sum += a.data[i * rest + j];
        const inv = 1 / sum;
        for (let i = 0; i < n0; i++) {
            const off = i * rest + j;
            out.data[off] = inv - 1 / a.data[off];
        }
    }
    return out;
}
class Mulberry32 {
    constructor(seed) {
        this.state = seed >>> 0;
    }
    random() {
        this.state = (this.state + 0x6d2b79f5) >>> 0;
        let t = this.state;
        t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
        t = (t ^ ((t + Math.imul(t ^ (t >>> 7), t | 61)) >>> 0)) >>> 0;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    categorical(probs) {
        let s = 0;
        for (let i = 0; i < probs.length; i++)
            s += probs[i];
        if (s <= 0)
            throw new Error("cannot sample from a zero distribution");
        const u = this.random();
        let acc = 0;
        for (let i = 0; i < probs.length; i++) {
            acc += probs[i] / s;
            if (u <= acc)
                return i;
        }
        return probs.length - 1;
    }
}
exports.Mulberry32 = Mulberry32;
