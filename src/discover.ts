import { exactSearch } from "./exact.js";
import { liftSigns } from "./lift.js";
import { Random } from "./random.js";
import { play, type Evaluator, type SearchOptions } from "./search.js";
import {
  checkField,
  matrixMultiplicationTensor,
  type Algorithm,
  type Field,
  type Shape,
} from "./tensor.js";
import { verify } from "./verify.js";

export interface DiscoveryOptions extends SearchOptions {
  field?: Field;
  engine?: "exact" | "mcts";
  maxRank?: number;
  maxNodes?: number;
  evaluate?: Evaluator;
  seed?: number;
}

export type Discovery = {
  engine: "exact" | "mcts";
  /** Candidate subspaces for exact search, expanded nodes for MCTS. */
  examined: number;
} & (
  | { status: "solved"; algorithm: Algorithm }
  | { status: "budget" | "exhausted" | "unlifted" | "move-limit" }
);

/** Search from the target alone. Published factorizations are a separate import. */
export function discover(
  shape: Shape,
  options: DiscoveryOptions = {},
): Discovery {
  const {
    field = "standard",
    engine = options.evaluate ? "mcts" : "exact",
    maxRank = shape[0] * shape[1] * shape[2],
  } = options;
  checkField(field);
  let algorithm: Algorithm, examined: number;
  if (engine === "exact") {
    if (options.evaluate) throw new Error("An evaluator requires MCTS");
    const result = exactSearch(
      matrixMultiplicationTensor(shape, "f2"),
      maxRank,
      options.maxNodes,
    );
    examined = result.checked;
    if (result.status !== "solved")
      return { engine, examined, status: result.status };
    const binary: Algorithm = { field: "f2", shape, factors: result.factors };
    const lifted = field === "standard" ? liftSigns(binary) : binary;
    if (!lifted) return { engine, examined, status: "unlifted" };
    algorithm = lifted;
  } else if (engine === "mcts") {
    const episode = play(
      matrixMultiplicationTensor(shape, field),
      maxRank,
      options.evaluate,
      options,
      new Random(options.seed),
    );
    examined = episode.expanded;
    if (!episode.solved) return { engine, examined, status: "move-limit" };
    algorithm = { shape, field, factors: episode.final.history };
  } else throw new RangeError("Unknown discovery engine");
  if (!verify(algorithm).valid)
    throw new Error("Discovered identity failed verification");
  return { engine, examined, status: "solved", algorithm };
}
