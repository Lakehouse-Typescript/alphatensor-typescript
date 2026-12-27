import {
  checkTensor,
  integer,
  isZero,
  type Factor,
  type Tensor3,
} from "./tensor.js";
import { verifyTensor } from "./verify.js";

interface Candidate {
  matrix: number;
  u: number;
  v: number;
}

// Rows are bitsets; labels carry a change of coordinates through elimination.
class Basis {
  readonly pivots = new Int32Array(31);
  readonly labels = new Int32Array(31);
  rank = 0;

  add(row: number) {
    let label = 1 << this.rank;
    while (row) {
      const pos = 31 - Math.clz32(row);
      if (!this.pivots[pos]) {
        this.pivots[pos] = row;
        this.labels[pos] = label;
        this.rank++;
        return true;
      }
      row ^= this.pivots[pos];
      label ^= this.labels[pos];
    }
    return false;
  }

  reduce(row: number) {
    let label = 0;
    for (let pos = 30; pos >= 0; pos--)
      if (row & (1 << pos)) {
        row ^= this.pivots[pos];
        label ^= this.labels[pos];
      }
    return { row, label };
  }
}

export type ExactResult = {
  /** Number of candidate subspaces examined. */
  checked: number;
  lowerBound: number;
} & (
  { status: "solved"; factors: Factor[] } | { status: "budget" | "exhausted" }
);

function bits(mask: number, n: number) {
  return Array.from({ length: n }, (_, i) => (mask >>> i) & 1);
}

/**
 * Complete small F2 search. A decomposition of length r exists iff all
 * third-mode slices lie in the span of r rank-one matrices. Search only
 * the extra dimensions needed beyond the slice space, in increasing order.
 */
export function exactSearch(
  target: Tensor3,
  maxRank: number,
  maxNodes = 2_000_000,
): ExactResult {
  checkTensor(target);
  integer(maxRank, "maxRank", 0);
  integer(maxNodes, "maxNodes");
  if (target.field !== "f2")
    throw new RangeError("Exact subspace search requires F2");
  const [a, b, c] = target.shape;
  if (a * b > 30 || a + b > 16)
    throw new RangeError("Exact search requires a*b <= 30 and a+b <= 16");
  if (isZero(target))
    return { status: "solved", checked: 0, lowerBound: 0, factors: [] };
  const slices = new Int32Array(c);
  for (let i = 0; i < a * b; i++)
    for (let k = 0; k < c; k++) slices[k] |= target.data[i * c + k] << i;
  const required = new Basis();
  for (const slice of slices) required.add(slice);
  if (maxRank < required.rank)
    return { status: "exhausted", checked: 0, lowerBound: required.rank };

  const groups = new Map<number, Candidate[]>();
  for (let u = 1; u < 1 << a; u++)
    for (let v = 1; v < 1 << b; v++) {
      let matrix = 0;
      for (let i = 0; i < a; i++) if (u & (1 << i)) matrix |= v << (i * b);
      const key = required.reduce(matrix).row;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push({ matrix, u, v });
    }
  const keys = Array.from(groups.keys())
    .filter(Boolean)
    .sort((x, y) => x - y);
  const span = [0];
  let checked = 0;
  let stopped = false;

  function solve(rank: number): Factor[] | undefined {
    const basis = new Basis(),
      selected: Candidate[] = [];
    for (const key of span)
      for (const candidate of groups.get(key) ?? []) {
        if (basis.add(candidate.matrix)) selected.push(candidate);
        if (basis.rank === rank) {
          // The rank-one basis now spans the entire proposed extension.
          const weights = Array.from(slices, (s) => basis.reduce(s).label);
          return selected.map(({ u, v }, j) => [
            bits(u, a),
            bits(v, b),
            weights.map((x) => (x >>> j) & 1),
          ]);
        }
      }
  }

  function extend(
    rank: number,
    depth: number,
    start: number,
    count: number,
  ): Factor[] | undefined {
    if (depth === 0) {
      if (checked === maxNodes) {
        stopped = true;
        return;
      }
      checked++;
      if (count >= rank) return solve(rank);
      return;
    }
    const size = span.length;
    for (let i = start; i < keys.length; i++) {
      const key = keys[i];
      let nextCount = count;
      // Prefer the smallest available generator of each coset.
      let accept = true;
      for (let j = 0; j < size; j++) {
        const other = span[j] ^ key;
        if (!other || (other < key && groups.has(other))) {
          accept = false;
          break;
        }
        span.push(other);
        nextCount += groups.get(other)?.length ?? 0;
      }
      const solution = accept
        ? extend(rank, depth - 1, i + 1, nextCount)
        : undefined;
      span.length = size;
      if (solution || stopped) return solution;
    }
  }

  for (let rank = required.rank; rank <= Math.min(a * b, maxRank); rank++) {
    const extra = rank - required.rank;
    if (extra > 12) return { status: "budget", checked, lowerBound: rank };
    const factors = extend(rank, extra, 0, groups.get(0)?.length ?? 0);
    if (factors) {
      if (!verifyTensor(target, factors).valid)
        throw new Error("Inconsistent subspace solution");
      return { status: "solved", factors, checked, lowerBound: rank };
    }
    if (stopped) return { status: "budget", checked, lowerBound: rank };
  }
  return { status: "exhausted", checked, lowerBound: maxRank + 1 };
}
