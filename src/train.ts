import { optim } from "pytorch-typescript";
import {
  augmentExample,
  augmentedPolicy,
  inverse,
  randomBasis,
  transformFactor,
  transformTensor,
} from "./basis.js";
import { move, startGame, terminal } from "./game.js";
import { type AlphaTensor, type Example } from "./model.js";
import { Random } from "./random.js";
import { play, type Episode, type SearchOptions } from "./search.js";
import {
  canonical,
  checkShape,
  integer,
  isZero,
  reconstruct,
  type Factor,
  type Field,
  type Shape,
  type Tensor3,
} from "./tensor.js";
import { verifyTensor } from "./verify.js";

/** Convert an ordered solution to one supervised target per residual. */
export function demonstration(
  target: Tensor3,
  factors: readonly Factor[],
): Example[] {
  if (!factors.length || !verifyTensor(target, factors).valid)
    throw new Error("Expected a valid nonempty demonstration");
  let state = startGame(target, factors.length);
  const examples: Example[] = [];
  for (const action of factors) {
    if (terminal(state)) break;
    examples.push({
      state,
      policy: [{ action: canonical(action), probability: 1 }],
      value: 0,
    });
    state = move(state, action);
  }
  examples.forEach((e, i) => {
    e.value = i - examples.length;
  });
  return examples;
}

function randomVector(size: number, field: Field, random: Random) {
  for (;;) {
    const v = Array.from({ length: size }, () => {
      if (field === "f2") return random.int(2);
      const x = random.next();
      return x < 0.001 ? -2 : x < 0.1 ? -1 : x < 0.9 ? 0 : x < 0.999 ? 1 : 2;
    });
    if (v.some(Boolean)) return v;
  }
}

/** A.12. Sample factors before forming the tensor. Reject cancellations to zero. */
export function syntheticExample(
  shape: Shape,
  field: Field,
  maxRank: number,
  random: Random,
): Example {
  integer(maxRank, "maxRank");
  checkShape(shape);
  for (;;) {
    const rank = random.int(maxRank) + 1;
    const factors = Array.from({ length: rank }, (): Factor =>
      canonical([
        randomVector(shape[0], field, random),
        randomVector(shape[1], field, random),
        randomVector(shape[2], field, random),
      ]),
    );
    const target = reconstruct(shape, field, factors);
    if (!isZero(target))
      return {
        state: startGame(target, rank),
        policy: [{ action: factors[0], probability: 1 }],
        value: -rank,
      };
  }
}

export function episodeExamples(episode: Episode): Example[] {
  return episode.decisions.map(({ state, policy }, i) => ({
    state,
    policy: policy
      .filter((e) => e.probability > 0)
      .map(({ action, probability }) => ({ action, probability })),
    value: episode.reward + i,
  }));
}

export interface TrainerOptions {
  seed?: number;
  learningRate?: number;
  weightDecay?: number;
  clipNorm?: number;
  /** Number of recent games retained for replay. */
  capacity?: number;
  bestCapacity?: number;
}

export interface TrainingOptions extends SearchOptions {
  limit: number;
  steps: number;
  batchSize?: number;
  /** Fraction of training positions sampled from fresh synthetic data. */
  syntheticFraction?: number;
  bestFraction?: number;
  /** Trusted training positions, such as a previously verified solution. */
  demonstrations?: readonly Example[];
  demonstrationFraction?: number;
  syntheticRank?: number;
  /** Generate a new self-play game every this many gradient steps. */
  playEvery?: number;
  augment?: boolean;
  changeBasis?: boolean;
}

export interface LossReport {
  policy: number;
  value: number;
  total: number;
  gradientNorm: number;
}

export interface TrainingReport {
  losses: LossReport[];
  games: number;
  solved: number;
  best?: Factor[];
}

interface RecordGame {
  examples: Example[];
  reward: number;
}

export class Trainer {
  readonly random: Random;
  readonly optimizer: optim.AdamW;
  private readonly capacity: number;
  private readonly bestCapacity: number;
  private readonly clipNorm: number;
  private readonly recent: RecordGame[] = [];
  private readonly best: RecordGame[] = [];

  constructor(
    readonly model: AlphaTensor,
    options: TrainerOptions = {},
  ) {
    this.random = new Random(options.seed ?? model.config.seed);
    this.capacity = integer(options.capacity ?? 256, "capacity");
    this.bestCapacity = integer(options.bestCapacity ?? 16, "bestCapacity");
    this.clipNorm = options.clipNorm ?? 4;
    if (!Number.isFinite(this.clipNorm) || this.clipNorm <= 0)
      throw new RangeError("Invalid gradient clipping norm");
    this.optimizer = new optim.AdamW(model.network.parameters(), {
      lr: options.learningRate ?? 0.003,
      weightDecay: options.weightDecay ?? 1e-5,
    });
  }

  trainStep(batch: readonly Example[]): LossReport {
    this.optimizer.zeroGrad();
    const loss = this.model.loss(batch);
    if (!Number.isFinite(loss.total.item())) throw new Error("Nonfinite loss");
    loss.total.backward();
    const gradientNorm = optim.clipGradNorm_(
      this.optimizer.params,
      this.clipNorm,
    );
    if (!Number.isFinite(gradientNorm)) throw new Error("Nonfinite gradient");
    this.optimizer.step();
    return {
      policy: loss.policy.item(),
      value: loss.value.item(),
      total: loss.total.item(),
      gradientNorm,
    };
  }

  private remember(episode: Episode) {
    const game = { examples: episodeExamples(episode), reward: episode.reward };
    this.recent.push(game);
    if (this.recent.length > this.capacity) this.recent.shift();
    if (!episode.solved) return;
    const factors = episode.final.history.slice();
    const last = factors.length - 1,
      i = this.random.int(factors.length);
    [factors[i], factors[last]] = [factors[last], factors[i]];
    const target = game.examples[0].state.residual;
    this.best.push({
      examples: demonstration(target, factors),
      reward: game.reward,
    });
    this.best.sort((a, b) => b.reward - a.reward);
    if (this.best.length > this.bestCapacity) this.best.pop();
  }

  /** Alternate sampled tree search with synthetic, recent and best-game updates. */
  train(target: Tensor3, options: TrainingOptions): TrainingReport {
    const {
      steps,
      batchSize = 4,
      limit,
      demonstrations = [],
      demonstrationFraction = demonstrations.length ? 0.5 : 0,
      syntheticFraction = demonstrations.length ? 0.2 : 0.5,
      bestFraction = Math.min(
        0.05,
        1 - syntheticFraction - demonstrationFraction,
      ),
      syntheticRank = limit,
      playEvery = 4,
      augment = true,
      changeBasis = false,
    } = options;
    for (const [name, n] of Object.entries({
      steps,
      batchSize,
      limit,
      syntheticRank,
      playEvery,
    }))
      integer(n, name);
    if (demonstrationFraction > 0 && !demonstrations.length)
      throw new RangeError("Missing demonstrations");
    if (!(
      syntheticFraction >= 0 &&
      bestFraction >= 0 &&
      demonstrationFraction >= 0 &&
      syntheticFraction + bestFraction + demonstrationFraction <= 1
    ))
      throw new RangeError("Invalid replay mixture");
    if (target.field !== this.model.config.field)
      throw new RangeError("Model arithmetic mismatch");
    this.model.codec.check(target.shape);
    if (isZero(target)) throw new Error("Training requires a nonzero target");
    const report: TrainingReport = { losses: [], games: 0, solved: 0 };
    const policy = augment
      ? augmentedPolicy(this.model.evaluate)
      : this.model.evaluate;
    const { field, shape } = target;
    for (let step = 0; step < steps; step++) {
      if (step % playEvery === 0) {
        const basis = changeBasis ? randomBasis(shape, this.random) : undefined;
        const episode = play(
          basis ? transformTensor(target, basis) : target,
          limit,
          policy,
          { simulations: 4, samples: 4, ...options },
          this.random,
        );
        report.games++;
        this.remember(episode);
        if (episode.solved) {
          report.solved++;
          const back = basis ? inverse(basis) : undefined;
          const factors = episode.final.history.map((f) =>
            back ? transformFactor(f, field, back) : f,
          );
          if (!verifyTensor(target, factors).valid)
            throw new Error("Self-play solution failed verification");
          if (!report.best || factors.length < report.best.length)
            report.best = factors;
        }
      }
      const batch = Array.from({ length: batchSize }, () => {
        const x = this.random.next() - demonstrationFraction;
        const buffer =
          this.best.length && x < syntheticFraction + bestFraction
            ? this.best
            : this.recent;
        const example =
          x < 0
            ? this.random.choice(demonstrations)
            : x < syntheticFraction
              ? syntheticExample(shape, field, syntheticRank, this.random)
              : this.random.choice(this.random.choice(buffer).examples);
        return augment ? augmentExample(example, this.random) : example;
      });
      report.losses.push(this.trainStep(batch));
    }
    return report;
  }
}
