import {
  canonical,
  checkTensor,
  integer,
  isZero,
  subtract,
  unit,
  type Factor,
  type Tensor3,
} from "./tensor.js";

export interface GameState {
  readonly residual: Tensor3;
  readonly history: readonly Factor[];
  readonly limit: number;
}

export function startGame(target: Tensor3, limit: number): GameState {
  checkTensor(target);
  integer(limit, "Move limit");
  return { residual: target, history: [], limit };
}

export function terminal(state: GameState) {
  return state.history.length >= state.limit || isZero(state.residual);
}

export function move(state: GameState, action: Factor): GameState {
  if (terminal(state)) throw new Error("Game has already ended");
  const residual = subtract(state.residual, action);
  return {
    residual,
    history: [...state.history, canonical(action)],
    limit: state.limit,
  };
}

// Fraction-free Gaussian elimination. Bareiss pivots keep intermediate
// integers bounded by minors, including when a column must be skipped.
function matrixRank(t: Tensor3, offset: number) {
  const [, rows, cols] = t.shape;
  const a = Array.from({ length: rows }, (_, i) =>
    Array.from(
      t.data.subarray(offset + i * cols, offset + (i + 1) * cols),
      BigInt,
    ),
  );
  let rank = 0,
    last = 1n;
  for (let j = 0; j < cols && rank < rows; j++) {
    let pivot = rank;
    while (pivot < rows && !a[pivot][j]) pivot++;
    if (pivot === rows) continue;
    [a[rank], a[pivot]] = [a[pivot], a[rank]];
    for (let i = rank + 1; i < rows; i++) {
      for (let k = j + 1; k < cols; k++) {
        const x = a[i][k] * a[rank][j] - a[i][j] * a[rank][k];
        a[i][k] = t.field === "f2" ? x & 1n : x / last;
      }
    }
    last = a[rank++][j];
  }
  return rank;
}

/** Sum of first-mode slice ranks, an upper bound on residual tensor rank. */
export function sliceRankBound(t: Tensor3) {
  const [a, b, c] = t.shape;
  let total = 0;
  for (let i = 0; i < a; i++) total += matrixRank(t, i * b * c);
  return total;
}

export function score(state: GameState) {
  if (!terminal(state)) throw new Error("Score requires a finished game");
  return -state.history.length - sliceRankBound(state.residual);
}

/** Cheap legal proposals for a cold start. Each removes one nonzero fiber. */
export function fiberActions(t: Tensor3): Factor[] {
  const [, b, c] = t.shape;
  const actions: Factor[] = [];
  const seen = new Set<string>();
  const strides = [b * c, c, 1];
  for (let d = 0; d < 3; d++) {
    const e = (d + 1) % 3,
      h = (d + 2) % 3;
    for (let i = 0; i < t.shape[e]; i++)
      for (let j = 0; j < t.shape[h]; j++) {
        const offset = i * strides[e] + j * strides[h];
        const fiber = Array.from({ length: t.shape[d] }, (_, k) =>
          Math.max(-2, Math.min(2, t.data[offset + k * strides[d]])),
        );
        if (!fiber.some(Boolean)) continue;
        const f: [number[], number[], number[]] = [[], [], []];
        f[d] = fiber;
        f[e] = unit(t.shape[e], i);
        f[h] = unit(t.shape[h], j);
        const action = canonical(f);
        const key = action.join();
        if (!seen.has(key)) {
          seen.add(key);
          actions.push(action);
        }
      }
  }
  return actions;
}
