import {
  dyadic,
  sparse,
  type Algorithm,
  type Factor,
  type Shape,
} from "./tensor.js";
import { verify } from "./verify.js";

export type Matrix = readonly (readonly number[])[];

/** Coordinate reads respect the source's layout, including transposed views. */
export interface MatrixView {
  readonly shape: readonly number[];
  get(row: number, column: number): number;
}

export type MatrixInput = readonly ArrayLike<number>[] | MatrixView;

function flatten(
  input: MatrixInput,
  rows: number,
  cols: number,
  binary: boolean,
) {
  const expected = () => new RangeError(`Expected a ${rows}x${cols} matrix`);
  if (!input || typeof input !== "object") throw expected();
  const view = "shape" in input ? input : undefined;
  const data = "shape" in input ? undefined : input;
  if (view) {
    if (
      view.shape?.length !== 2 ||
      view.shape[0] !== rows ||
      view.shape[1] !== cols ||
      typeof view.get !== "function"
    )
      throw expected();
  } else if (!Array.isArray(data) || data.length !== rows) throw expected();
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    const row = data?.[i];
    if (!view && row?.length !== cols) throw expected();
    for (let j = 0; j < cols; j++) {
      const x = view ? view.get(i, j) : row![j];
      if (!Number.isFinite(x) || (binary && !Number.isSafeInteger(x)))
        throw new RangeError("Invalid matrix element");
      out[i * cols + j] = binary ? x & 1 : x;
    }
  }
  return out;
}

function dot(v: [number, number][], x: Float64Array) {
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    const term = v[i];
    sum += x[term[0]] * term[1];
  }
  return sum;
}

/** Verify once, then reuse the sparse linear forms for many products. */
export function compile(algorithm: Algorithm) {
  if (!verify(algorithm).valid)
    throw new Error("Invalid matrix multiplication identity");
  const [m, n, p] = algorithm.shape;
  const binary = algorithm.field === "f2";
  // The third factor addresses the transpose of the product. Resolve each
  // destination once while taking a snapshot of the nonzero coefficients.
  const forms = algorithm.factors.map(([u, v, w]) => ({
    u: sparse(u),
    v: sparse(v),
    targets: sparse(w).map(([idx, weight]) => ({
      row: idx % m,
      col: Math.floor(idx / m),
      weight,
    })),
  }));
  return (left: MatrixInput, right: MatrixInput): number[][] => {
    const a = flatten(left, m, n, binary),
      b = flatten(right, n, p, binary);
    const result = Array.from({ length: m }, () => Array<number>(p).fill(0));
    for (const { u, v, targets } of forms) {
      const product = dot(u, a) * dot(v, b);
      for (const { row, col, weight } of targets) {
        result[row][col] += weight * product;
        if (binary) result[row][col] &= 1;
      }
    }
    return result;
  };
}

export function multiply(
  algorithm: Algorithm,
  left: MatrixInput,
  right: MatrixInput,
) {
  return compile(algorithm)(left, right);
}

function sparseFactor(f: Factor) {
  return f.map((v) => ({ length: v.length, entries: sparse(v) }));
}
type SparseVector = ReturnType<typeof sparseFactor>[number];

function coefficientProduct(x: number, y: number) {
  const product = x * y;
  if (Math.abs(x) === 1 || Math.abs(y) === 1) return product;
  if (
    Number.isSafeInteger(product) &&
    Number.isInteger(x) &&
    Number.isInteger(y)
  )
    return product;
  if (Number.isFinite(product) && product !== 0) {
    // A rounded coefficient can invalidate the identity even if both factors verify.
    const a = dyadic(x),
      b = dyadic(y),
      c = dyadic(product);
    const exact = (BigInt(a.mantissa) * BigInt(b.mantissa)) << BigInt(c.bits);
    if (exact === BigInt(c.mantissa) << BigInt(a.bits + b.bits)) return product;
  }
  throw new RangeError(
    "Composed coefficient requires greater numeric precision",
  );
}

function kron(a: SparseVector, b: SparseVector, colsA: number, colsB: number) {
  const v = Array<number>(a.length * b.length).fill(0);
  for (const [i, x] of a.entries)
    for (const [j, y] of b.entries) {
      const row =
        Math.floor(i / colsA) * (b.length / colsB) + Math.floor(j / colsB);
      v[row * colsA * colsB + (i % colsA) * colsB + (j % colsB)] =
        coefficientProduct(x, y);
    }
  return v;
}

/** Compose an outer block algorithm and a scalar algorithm for each block product. */
export function compose(outer: Algorithm, inner: Algorithm): Algorithm {
  if (outer.field !== inner.field)
    throw new RangeError("Arithmetic fields must match");
  if (!verify(outer).valid || !verify(inner).valid)
    throw new Error("Invalid component identity");
  const [a, b, c] = outer.shape,
    [x, y, z] = inner.shape;
  const shape: Shape = [a * x, b * y, c * z];
  const [m, n, p] = shape;
  if (
    (m * n + n * p + p * m) * outer.factors.length * inner.factors.length >
    2 ** 24
  )
    throw new RangeError("Composed factors exceed 2^24 entries");
  const factors: Factor[] = [];
  const blocks = inner.factors.map(sparseFactor);
  for (const factor of outer.factors) {
    const f = sparseFactor(factor);
    for (const g of blocks)
      factors.push([
        kron(f[0], g[0], b, y),
        kron(f[1], g[1], c, z),
        kron(f[2], g[2], a, x),
      ]);
  }
  return { shape, field: outer.field, factors };
}
