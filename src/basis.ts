import { Random } from "./random.js";
import {
  canonical,
  checkFactor,
  checkShape,
  type Factor,
  type Field,
  type Shape,
  type Tensor3,
} from "./tensor.js";
import { type GameState } from "./game.js";
import { type Evaluator } from "./search.js";
import { type Example } from "./model.js";

type Operation =
  | { kind: "flip"; i: number }
  | { kind: "swap"; i: number; j: number }
  | { kind: "add"; i: number; j: number; sign: number };

export interface BasisChange {
  readonly shape: Shape;
  readonly operations: readonly (readonly Operation[])[];
}

export function signedPermutation(shape: Shape, random: Random): BasisChange {
  checkShape(shape);
  const operations = shape.map((n) => {
    const ops: Operation[] = [];
    for (let i = n - 1; i >= 0; i--) {
      const j = random.int(i + 1);
      if (i !== j) ops.push({ kind: "swap", i, j });
      if (random.next() < 0.5) ops.push({ kind: "flip", i });
    }
    return ops;
  });
  return { shape, operations };
}

/** A.13. Form P L by row operations. Reverse them to recover exact factors. */
export function randomBasis(
  shape: Shape,
  random: Random,
  density = 0.015,
): BasisChange {
  checkShape(shape);
  if (!(density >= 0 && density <= 1))
    throw new RangeError("Invalid basis density");
  const bySize = new Map<number, Operation[]>();
  for (const n of shape) {
    if (bySize.has(n)) continue;
    const ops: Operation[] = [];
    // Each pass reads source rows before modifying them.
    for (const lower of [true, false])
      for (let row = 0; row < n; row++) {
        const i = lower ? n - 1 - row : row;
        if (random.next() < 0.5) ops.push({ kind: "flip", i });
        for (let j = lower ? 0 : i + 1; j < (lower ? i : n); j++)
          if (random.next() < density)
            ops.push({ kind: "add", i, j, sign: random.next() < 0.5 ? -1 : 1 });
      }
    bySize.set(n, ops);
  }
  return { shape, operations: shape.map((n) => bySize.get(n)!) };
}

export function inverse(change: BasisChange): BasisChange {
  return {
    shape: change.shape,
    operations: change.operations.map((ops) =>
      ops
        .slice()
        .reverse()
        .map((op) => (op.kind === "add" ? { ...op, sign: -op.sign } : op)),
    ),
  };
}

function apply(
  data: Float64Array | number[],
  base: number,
  stride: number,
  ops: readonly Operation[],
  field: Field,
) {
  for (const op of ops) {
    const i = base + op.i * stride;
    if (op.kind === "swap") {
      const j = base + op.j * stride;
      [data[i], data[j]] = [data[j], data[i]];
    } else {
      const x =
        op.kind === "flip"
          ? -data[i]
          : data[i] + op.sign * data[base + op.j * stride];
      if (!Number.isSafeInteger(x))
        throw new RangeError("Basis change overflow");
      data[i] = field === "f2" ? x & 1 : x || 0;
    }
  }
}

export function transformTensor(t: Tensor3, change: BasisChange): Tensor3 {
  if (t.shape.some((n, i) => n !== change.shape[i]))
    throw new RangeError("Incompatible basis dimensions");
  const data = t.data.slice();
  const [, b, c] = t.shape;
  const strides = [b * c, c, 1];
  for (let d = 0; d < 3; d++) {
    const u = (d + 1) % 3,
      v = (d + 2) % 3;
    for (let i = 0; i < t.shape[u]; i++)
      for (let j = 0; j < t.shape[v]; j++)
        apply(
          data,
          i * strides[u] + j * strides[v],
          strides[d],
          change.operations[d],
          t.field,
        );
  }
  return { ...t, data };
}

export function transformFactor(
  f: Factor,
  field: Field,
  change: BasisChange,
): Factor {
  checkFactor(f, change.shape, field, true);
  const out: [number[], number[], number[]] = [
    f[0].slice(),
    f[1].slice(),
    f[2].slice(),
  ];
  out.forEach((v, i) => apply(v, 0, 1, change.operations[i], field));
  return canonical(out);
}

function transformState(state: GameState, change: BasisChange): GameState {
  return {
    ...state,
    residual: transformTensor(state.residual, change),
    history: state.history.map((f) =>
      transformFactor(f, state.residual.field, change),
    ),
  };
}

export function augmentExample(example: Example, random: Random): Example {
  const { shape, field } = example.state.residual;
  const change = signedPermutation(shape, random);
  return {
    state: transformState(example.state, change),
    value: example.value,
    policy: example.policy.map(({ action, probability }) => ({
      action: transformFactor(action, field, change),
      probability,
    })),
  };
}

export function augmentedPolicy(evaluate: Evaluator): Evaluator {
  return (state, n, random) => {
    const { shape, field } = state.residual;
    const change = signedPermutation(shape, random);
    const back = inverse(change);
    const { value, actions } = evaluate(
      transformState(state, change),
      n,
      random,
    );
    return {
      value,
      actions: actions.map((f) => transformFactor(f, field, back)),
    };
  };
}

export type { Operation as BasisOperation };
