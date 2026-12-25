/** Float64 helpers matching the Python core. */
export declare const EPS = 1e-16;
export declare class Tensor {
    shape: number[];
    data: Float64Array;
    constructor(shape: number[], data?: Float64Array | number[]);
    clone(): Tensor;
    get size(): number;
    index(idx: number[]): number;
    at(idx: number[]): number;
    setAt(idx: number[], value: number): void;
    slice0(i: number): Tensor;
    toNested(): Nested;
    static fromNested(x: Nested): Tensor;
    static vector(xs: number[]): Tensor;
    static zeros(shape: number[]): Tensor;
}
export type Nested = number | Nested[];
export declare function asVec(x: number[] | Float64Array | Tensor): Float64Array;
export declare function softmax(x: ArrayLike<number>): Float64Array;
export declare function logStable(x: number): number;
export declare function entropy(p: ArrayLike<number>): number;
export declare function factorDot(tensor: Tensor, qs: Float64Array[]): Float64Array;
export declare function contractExcept(tensor: Tensor, qs: Float64Array[], keep: number): Float64Array;
export declare function outerProduct(vectors: Float64Array[]): Tensor;
export declare function wnorm(counts: Tensor): Tensor;
export declare class Mulberry32 {
    state: number;
    constructor(seed: number);
    random(): number;
    categorical(probs: ArrayLike<number>): number;
}
