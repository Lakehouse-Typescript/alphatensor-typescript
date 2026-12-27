export type Shape = readonly [number, number, number];
export type Field = "standard" | "f2";
export type Factor = readonly [
  readonly number[],
  readonly number[],
  readonly number[],
];

export interface Tensor3 {
  readonly shape: Shape;
  readonly field: Field;
  /** Row-major, with the third index changing fastest. */
  readonly data: Float64Array;
}

export interface Algorithm {
  /** Matrix dimensions m, n, p for multiplying m × n by n × p. */
  readonly shape: Shape;
  readonly field: Field;
  readonly factors: readonly Factor[];
}

export function integer(x: number, name: string, min = 1): number {
  if (!Number.isSafeInteger(x) || x < min)
    throw new RangeError(`${name} must be an integer >= ${min}`);
  return x;
}

export function checkShape(shape: Shape) {
  if (!Array.isArray(shape) || shape.length !== 3)
    throw new TypeError("Expected three dimensions");
  for (const n of shape) integer(n, "Dimension");
}

export function checkField(field: Field) {
  if (field !== "standard" && field !== "f2")
    throw new RangeError("Arithmetic must be standard or f2");
}

export function tensorShape(shape: Shape): Shape {
  checkShape(shape);
  const [m, n, p] = shape;
  return [m * n, n * p, p * m];
}

export function checkTensor(t: Tensor3) {
  checkShape(t.shape);
  checkField(t.field);
  const [a, b, c] = t.shape;
  if (t.data.length !== a * b * c)
    throw new RangeError("Tensor length does not match shape");
  for (let i = 0; i < t.data.length; i++) {
    const x = t.data[i];
    if (!Number.isSafeInteger(x) || (t.field === "f2" && x !== 0 && x !== 1))
      throw new RangeError("Invalid tensor entry");
  }
}

export function tensor(
  shape: Shape,
  field: Field,
  data?: ArrayLike<number>,
): Tensor3 {
  checkShape(shape);
  checkField(field);
  const size = shape[0] * shape[1] * shape[2];
  if (size > 2 ** 24) throw new RangeError("Dense tensor exceeds 2^24 entries");
  if (data && data.length !== size)
    throw new RangeError("Tensor length does not match shape");
  const values = new Float64Array(size);
  if (data)
    for (let i = 0; i < size; i++) {
      const x = data[i];
      if (!Number.isSafeInteger(x))
        throw new RangeError("Expected safe integer tensor entries");
      values[i] = field === "f2" ? x & 1 : x;
    }
  return { shape: [...shape], field, data: values };
}

/** The third mode indexes (AB)^T, as in the published factor archives. */
export function matrixMultiplicationTensor(
  shape: Shape,
  field: Field = "standard",
): Tensor3 {
  const t = tensor(tensorShape(shape), field);
  const [m, n, p] = shape;
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++)
      for (let k = 0; k < p; k++)
        t.data[((i * n + j) * n * p + j * p + k) * p * m + k * m + i] = 1;
  return t;
}

export function checkFactor(
  f: Factor,
  shape: Shape,
  field: Field,
  integral = false,
) {
  if (!Array.isArray(f) || f.length !== 3)
    throw new TypeError("Expected a triple of factor vectors");
  for (let i = 0; i < 3; i++) {
    const v = f[i];
    if (!Array.isArray(v) || v.length !== shape[i])
      throw new RangeError(`Invalid factor length on mode ${i}`);
    let nonzero = false;
    for (const x of v) {
      if (!Number.isFinite(x) || (integral && !Number.isSafeInteger(x)))
        throw new RangeError("Invalid factor coefficient");
      if (field === "f2" && x !== 0 && x !== 1)
        throw new RangeError("F2 factors require binary coefficients");
      if (x !== 0) nonzero = true;
    }
    if (!nonzero)
      throw new RangeError("A rank-one factor needs three nonzero vectors");
  }
}

export function canonical(f: Factor): Factor {
  const a = Math.sign(f[0].find((x) => x !== 0) ?? 0),
    b = Math.sign(f[1].find((x) => x !== 0) ?? 0);
  if (!a || !b || !f[2].some(Boolean))
    throw new RangeError("Zero factor vector");
  const scale = (v: readonly number[], s: number) =>
    v.map((x) => (x === 0 ? 0 : x * s));
  return [scale(f[0], a), scale(f[1], b), scale(f[2], a * b)];
}

export function unit(length: number, index: number) {
  const v = Array<number>(length).fill(0);
  v[index] = 1;
  return v;
}

export function sparse(v: readonly number[]) {
  const entries: [number, number][] = [];
  for (let i = 0; i < v.length; i++) if (v[i]) entries.push([i, v[i]]);
  return entries;
}

/** Represent a finite coefficient as mantissa / 2^bits. */
export function dyadic(x: number) {
  let bits = 0;
  while (!Number.isInteger(x)) {
    x *= 2;
    bits++;
  }
  return { mantissa: x, bits };
}

/** Add signed rank-one contributions with checked integer arithmetic. */
export function accumulate(t: Tensor3, f: Factor, sign: 1 | -1) {
  checkFactor(f, t.shape, t.field, true);
  const [, b, c] = t.shape;
  const [u, v, w] = f.map(sparse);
  for (const [i, x] of u)
    for (const [j, y] of v)
      for (const [k, z] of w) {
        const idx = (i * b + j) * c + k;
        if (t.field === "f2") t.data[idx] ^= 1;
        else {
          const term = x * y * z;
          const next = t.data[idx] + sign * term;
          if (!Number.isSafeInteger(term) || !Number.isSafeInteger(next))
            throw new RangeError("Integer tensor overflow");
          t.data[idx] = next;
        }
      }
}

export function reconstruct(
  shape: Shape,
  field: Field,
  factors: readonly Factor[],
): Tensor3 {
  const out = tensor(shape, field);
  for (const f of factors) accumulate(out, f, 1);
  return out;
}

export function subtract(t: Tensor3, f: Factor): Tensor3 {
  const result = { ...t, data: t.data.slice() };
  accumulate(result, f, -1);
  return result;
}

export function isZero(t: Tensor3): boolean {
  return !t.data.some((x) => x !== 0);
}

export function schoolbook(shape: Shape, field: Field = "standard"): Algorithm {
  const [a, b, c] = tensorShape(shape);
  checkField(field);
  const [m, n, p] = shape;
  if ((a + b + c) * m * n * p > 2 ** 24)
    throw new RangeError("Schoolbook factors exceed 2^24 entries");
  const factors: Factor[] = [];
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++)
      for (let k = 0; k < p; k++)
        factors.push([
          unit(a, i * n + j),
          unit(b, j * p + k),
          unit(c, k * m + i),
        ]);
  return { shape, field, factors };
}
