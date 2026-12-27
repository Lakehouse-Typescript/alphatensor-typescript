import {
  type GameState,
  fiberActions,
  move,
  score,
  sliceRankBound,
  startGame,
  terminal,
} from "./game.js";
import { Random } from "./random.js";
import {
  canonical,
  checkFactor,
  integer,
  isZero,
  type Factor,
  type Tensor3,
} from "./tensor.js";

export interface Prediction {
  /** Samples with replacement. Repeated actions contribute to the empirical prior. */
  actions: readonly Factor[];
  value: number;
}

export type Evaluator = (
  state: GameState,
  samples: number,
  random: Random,
) => Prediction;

export const fiberPolicy: Evaluator = ({ residual }) => ({
  actions: fiberActions(residual),
  value: -sliceRankBound(residual),
});

export interface SearchOptions {
  simulations?: number;
  samples?: number;
  exploration?: number;
  /** Visit count at which adaptive temperature starts smoothing the policy. */
  visitThreshold?: number;
  /** Play the most visited action instead of sampling among high-value actions. */
  greedy?: boolean;
}

export interface MoveStat {
  action: Factor;
  prior: number;
  visits: number;
  value: number;
  probability: number;
}

interface Node {
  edges: MoveStat[];
  visits: number;
  value: number;
}

export interface Decision {
  state: GameState;
  policy: MoveStat[];
  action: Factor;
}

export interface Episode {
  decisions: Decision[];
  final: GameState;
  solved: boolean;
  reward: number;
  expanded: number;
  /** First visits to distinct edges that lead into an already expanded node. */
  transpositions: number;
}

/** Search one game with a shared tree. A move costs one, even on the winning edge. */
export function play(
  target: Tensor3,
  limit: number,
  evaluate: Evaluator = fiberPolicy,
  options: SearchOptions = {},
  random = new Random(),
): Episode {
  const simulations = integer(options.simulations ?? 16, "simulations");
  const samples = integer(options.samples ?? 8, "samples");
  const c = options.exploration ?? 1.25;
  if (!Number.isFinite(c) || c < 0)
    throw new RangeError("Invalid exploration coefficient");
  const threshold = integer(
    options.visitThreshold ?? Math.max(2, simulations),
    "visitThreshold",
    2,
  );
  const tree = new Map<string, Node>();
  let transpositions = 0;
  function lookup(state: GameState) {
    // Steps are part of the key because equal tensors can have different move budgets.
    const key = state.history.length + ":" + state.residual.data.join();
    let node = tree.get(key);
    if (node) return { node, fresh: false };
    const { actions, value } = evaluate(state, samples, random);
    if (!Number.isFinite(value) || !actions.length)
      throw new Error("Expected samples and a finite value");
    const unique = new Map<string, MoveStat>();
    for (const f of actions) {
      checkFactor(f, target.shape, target.field, true);
      const action = canonical(f);
      const id = action.join();
      const existing = unique.get(id);
      if (existing) existing.prior += 1 / actions.length;
      else
        unique.set(id, {
          action,
          prior: 1 / actions.length,
          visits: 0,
          value,
          probability: 0,
        });
    }
    node = { edges: Array.from(unique.values()), visits: 0, value };
    tree.set(key, node);
    return { node, fresh: true };
  }

  function simulate(root: GameState, initial: Node) {
    let node = initial,
      state = root,
      leaf = 0;
    const path: [Node, MoveStat][] = [];
    for (;;) {
      const scale =
        (c + Math.log1p((node.visits + 1) / 19652)) *
        Math.sqrt(node.visits + 1);
      let best = -Infinity,
        edge = node.edges[0];
      for (const option of node.edges) {
        const bound =
          option.value + (option.prior * scale) / (1 + option.visits);
        if (bound > best) {
          best = bound;
          edge = option;
        }
      }
      path.push([node, edge]);
      state = move(state, edge.action);
      if (terminal(state)) {
        leaf = -sliceRankBound(state.residual);
        break;
      }
      const next = lookup(state);
      if (!next.fresh && edge.visits === 0) transpositions++;
      node = next.node;
      if (next.fresh) {
        leaf = node.value;
        break;
      }
    }
    for (let i = path.length - 1; i >= 0; i--) {
      const [parent, edge] = path[i];
      parent.visits++;
      leaf -= 1;
      edge.visits++;
      edge.value += (leaf - edge.value) / edge.visits;
    }
  }

  let state = startGame(target, limit);
  const decisions: Decision[] = [];
  while (!terminal(state)) {
    const { node } = lookup(state);
    for (let i = 0; i < simulations; i++) simulate(state, node);
    const exponent =
      node.visits > threshold ? Math.log(threshold) / Math.log(node.visits) : 1;
    const counts = node.edges.map((e) => e.visits ** exponent);
    const sum = counts.reduce((a, b) => a + b, 0);
    const policy = node.edges.map((e, i) => ({
      ...e,
      probability: counts[i] / sum,
    }));
    const most = policy.reduce((x, y) => (y.visits > x.visits ? y : x));
    const chosen = options.greedy
      ? most
      : policy[
          random.weighted(
            policy.map((e) => (e.value >= most.value ? e.probability : 0)),
          )
        ];
    decisions.push({ state, policy, action: chosen.action });
    state = move(state, chosen.action);
  }
  return {
    decisions,
    final: state,
    solved: isZero(state.residual),
    reward: score(state),
    expanded: tree.size,
    transpositions,
  };
}
