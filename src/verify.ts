import {
  checkFactor,
  checkTensor,
  dyadic,
  matrixMultiplicationTensor,
  sparse,
  type Algorithm,
  type Factor,
  type Shape,
  type Tensor3,
} from "./tensor.js";

export interface Verification {
  readonly valid: boolean;
  readonly rank: number;
  readonly mismatches: number;
  readonly firstMismatch?: {
    readonly index: Shape;
    readonly expected: number;
    /** Exact integer or rational, even when the coefficient exceeds Number precision. */
    readonly actual: string;
  };
}

// Each finite binary64 coefficient represents a dyadic rational. Find the
// common power-of-two denominator needed by each of the three modes.
function scales(t: Tensor3, factors: readonly Factor[]) {
  const bits = [0, 0, 0];
  let bound = 0;
  for (const f of factors) {
    checkFactor(f, t.shape, t.field);
    let product = 1;
    for (let mode = 0; mode < 3; mode++) {
      let max = 0;
      for (const x of f[mode]) {
        if (!Number.isInteger(x))
          bits[mode] = Math.max(bits[mode], dyadic(x).bits);
        max = Math.max(max, Math.abs(x));
      }
      product *= Math.ceil(max);
    }
    bound += product;
  }
  const shift = bits[0] + bits[1] + bits[2];
  // Round the maximum per factor up to an integer before relying on double
  // precision. A full bit of headroom covers rounding of the bound itself.
  return { bits, shift, small: bound * 2 ** shift < 2 ** 52 };
}

function fraction(n: bigint, bits: number) {
  while (bits > 0 && n % 2n === 0n) {
    n /= 2n;
    bits--;
  }
  return bits === 0 ? String(n) : `${n}/${1n << BigInt(bits)}`;
}

/** Compare all coefficients, including the zeros that exclude cross-terms. */
export function verifyTensor(
  target: Tensor3,
  factors: readonly Factor[],
): Verification {
  checkTensor(target);
  if (!Array.isArray(factors as unknown))
    throw new TypeError("Expected an array of factors");
  const [, b, c] = target.shape;
  const { bits, shift, small } = scales(target, factors);
  const binary = target.field === "f2";
  const data = small ? new Float64Array(target.data.length) : undefined;
  const exact = new Map<number, bigint>();
  for (const f of factors) {
    if (data) {
      const [u, v, w] = f.map((xs, mode) =>
        sparse(xs).map(([i, x]) => [i, x * 2 ** bits[mode]] as const),
      );
      for (const [i, x] of u)
        for (const [j, y] of v)
          for (const [k, z] of w) data[(i * b + j) * c + k] += x * y * z;
    } else {
      const [u, v, w] = f.map((xs, mode) =>
        sparse(xs).map(([i, x]) => {
          const d = dyadic(x);
          return [
            i,
            BigInt(d.mantissa) << BigInt(bits[mode] - d.bits),
          ] as const;
        }),
      );
      for (const [i, x] of u)
        for (const [j, y] of v)
          for (const [k, z] of w) {
            const key = (i * b + j) * c + k;
            exact.set(key, (exact.get(key) ?? 0n) + x * y * z);
          }
    }
  }
  let mismatches = 0,
    firstMismatch: Verification["firstMismatch"];
  for (let idx = 0; idx < target.data.length; idx++) {
    const expected = target.data[idx];
    const actual = data
      ? binary
        ? data[idx] & 1
        : data[idx]
      : (exact.get(idx) ?? 0n);
    if (
      typeof actual === "number"
        ? actual === expected * 2 ** shift
        : actual === BigInt(expected) << BigInt(shift)
    )
      continue;
    mismatches++;
    firstMismatch ??= {
      index: [Math.floor(idx / (b * c)), Math.floor(idx / c) % b, idx % c],
      expected,
      actual: fraction(BigInt(actual), shift),
    };
  }
  return {
    valid: mismatches === 0,
    rank: factors.length,
    mismatches,
    ...(firstMismatch && { firstMismatch }),
  };
}

export function verify(algorithm: Algorithm) {
  const { field, shape, factors } = algorithm;
  if (field === undefined) throw new TypeError("Expected an arithmetic field");
  return verifyTensor(matrixMultiplicationTensor(shape, field), factors);
}
