import { nn, torch, type Tensor } from "pytorch-typescript";
import { type GameState } from "./game.js";
import { Network, type NetworkConfig, type NetworkOptions } from "./network.js";
import { Random } from "./random.js";
import { type Evaluator } from "./search.js";
import { integer, type Factor } from "./tensor.js";
import { ActionCodec } from "./tokens.js";

export type { NetworkOptions, NetworkConfig } from "./network.js";

export interface Example {
  state: GameState;
  policy: readonly { action: Factor; probability: number }[];
  value: number;
}

export function quantileLoss(predicted: Tensor, targets: Tensor) {
  const count = predicted.size(-1);
  const tau = torch.arange(count).add(0.5).div(count);
  const delta = targets.unsqueeze(-1).sub(predicted);
  const error = delta.abs();
  const huber = torch.where(
    error.lt(1),
    delta.square().mul(0.5),
    error.sub(0.5),
  );
  const weight = tau.sub(delta.lt(0).to("float32")).abs();
  return huber.mul(weight).mean(-1);
}

export function riskValue(quantiles: readonly number[], threshold = 0.75) {
  if (!quantiles.length || !(threshold >= 0 && threshold < 1))
    throw new RangeError("Invalid quantile range");
  const upper = quantiles.slice(
    Math.min(
      quantiles.length - 1,
      Math.floor(threshold * quantiles.length + 0.5),
    ),
  );
  return upper.reduce((sum, x) => sum + x, 0) / upper.length;
}

function configure(options: NetworkOptions, codec: ActionCodec): NetworkConfig {
  const {
    size,
    field,
    width = 16,
    heads = 2,
    torsoLayers = 1,
    policyLayers = 1,
    history = 7,
    quantiles = 8,
    seed = 1,
  } = options;
  for (const [name, value] of Object.entries({
    width,
    heads,
    torsoLayers,
    policyLayers,
    quantiles,
  }))
    integer(value, name);
  integer(history, "history", 0);
  if (width % heads !== 0)
    throw new RangeError("Width must be divisible by heads");
  if (!Number.isSafeInteger(seed)) throw new RangeError("Invalid model seed");
  if (
    size > 128 ||
    width > 2048 ||
    torsoLayers > 32 ||
    policyLayers > 32 ||
    history > 64 ||
    quantiles > 1024
  )
    throw new RangeError("Network configuration exceeds supported dimensions");
  return {
    size,
    field,
    width,
    heads,
    torsoLayers,
    policyLayers,
    history,
    quantiles,
    tokenWidth: codec.width,
    seed: seed >>> 0,
  };
}

export class AlphaTensor {
  readonly config: NetworkConfig;
  readonly codec: ActionCodec;
  readonly network: Network;

  constructor(options: NetworkOptions) {
    this.codec = new ActionCodec(
      options.size,
      options.field,
      options.tokenWidth,
    );
    const config = (this.config = Object.freeze(
      configure(options, this.codec),
    ));
    const previous = torch.getRngState();
    try {
      torch.manualSeed(config.seed);
      this.network = new Network(config, this.codec);
    } finally {
      torch.setRngState(previous);
    }
  }

  /** Score target sequences in one pass using shifted teacher forcing. */
  teacherForce(states: readonly GameState[], actions: readonly Factor[]) {
    if (!states.length || states.length !== actions.length)
      throw new RangeError("Mismatched training examples");
    const tokens = actions.map((f, i) =>
      this.codec.encode(f, states[i].residual.shape),
    );
    return this.network.decode(
      this.network.encode(states),
      tokens.map((t) => t.slice(0, -1)),
    );
  }

  /** Average over positions, summing token losses within each full action. */
  loss(examples: readonly Example[]) {
    if (!examples.length) throw new RangeError("Empty batch");
    const indices: number[] = [],
      targets: number[][] = [],
      weights: number[] = [],
      returns: number[] = [];
    examples.forEach(({ state, policy, value }, i) => {
      if (!Number.isFinite(value)) throw new RangeError("Invalid return");
      let sum = 0;
      for (const { probability, action } of policy) {
        if (!(probability >= 0 && probability <= 1))
          throw new RangeError("Invalid target probability");
        if (!probability) continue;
        sum += probability;
        indices.push(i);
        targets.push(this.codec.encode(action, state.residual.shape));
        weights.push(probability / examples.length);
        returns.push(value);
      }
      if (Math.abs(sum - 1) > 1e-6)
        throw new RangeError("Target probabilities must sum to one");
    });
    const encoded = this.network.encode(examples.map((e) => e.state));
    const memory = encoded.indexSelect(
      0,
      torch.tensor(indices, { dtype: "int32" }),
    );
    const { logits, quantiles } = this.network.decode(
      memory,
      targets.map((t) => t.slice(0, -1)),
    );
    const ce = nn.functional.crossEntropy(
      logits.reshape(-1, this.codec.vocab),
      torch.tensor(targets, { dtype: "int32" }).flatten(),
      { reduction: "none" },
    );
    const w = torch.tensor(weights);
    const policy = ce
      .reshape(targets.length, this.codec.steps)
      .sum(1)
      .mul(w)
      .sum();
    const value = quantileLoss(quantiles, torch.tensor(returns)).mul(w).sum();
    return { policy, value, total: policy.add(value) };
  }

  /** Batched ancestral sampling, restricted to legal factors of the current shape. */
  predict(state: GameState, samples = 8, random = new Random()) {
    integer(samples, "samples");
    return torch.noGrad(() => {
      const shared = this.network.encode([state]);
      const memory = shared.expand([samples, shared.size(1), shared.size(2)]);
      const tokens = Array.from({ length: samples }, (): number[] => []);
      const logProbabilities = Array<number>(samples).fill(0);
      let quantiles: number[] = [];
      for (let step = 0; step < this.codec.steps; step++) {
        const result = this.network.decode(memory, tokens);
        if (!step) quantiles = Array.from(result.quantiles.select(0, 0).data);
        const logits = result.logits.select(1, step).data;
        for (let i = 0; i < samples; i++) {
          const weights = new Float64Array(this.codec.vocab);
          let max = -Infinity;
          for (let t = 0; t < weights.length; t++) {
            weights[t] = this.codec.allowed(tokens[i], t, state.residual.shape)
              ? logits[i * weights.length + t]
              : -Infinity;
            max = Math.max(max, weights[t]);
          }
          let sum = 0;
          for (let t = 0; t < weights.length; t++)
            sum += weights[t] = Math.exp(weights[t] - max);
          const token = random.weighted(weights);
          logProbabilities[i] += Math.log(weights[token] / sum);
          tokens[i].push(token);
        }
      }
      const actions = tokens.map((t) =>
        this.codec.decode(t, state.residual.shape),
      );
      return {
        actions,
        logProbabilities,
        quantiles,
        value: riskValue(quantiles),
      };
    });
  }

  readonly evaluate: Evaluator = (state, samples, random) =>
    this.predict(state, samples, random);

  /** Portable model-only checkpoint with the architecture stored as an int32 tensor. */
  save(): Uint8Array {
    const {
      size,
      field,
      width,
      heads,
      torsoLayers,
      policyLayers,
      history,
      quantiles,
      tokenWidth,
      seed,
    } = this.config;
    return torch.saveSafeTensors({
      config: torch.tensor(
        [
          1,
          size,
          field === "f2" ? 1 : 0,
          width,
          heads,
          torsoLayers,
          policyLayers,
          history,
          quantiles,
          tokenWidth,
          seed | 0,
        ],
        { dtype: "int32" },
      ),
      ...this.network.stateDict(),
    });
  }

  static load(bytes: Uint8Array) {
    const { config, ...state } = torch.loadSafeTensors(bytes);
    if (config?.dtype !== "int32" || config.ndim !== 1 || config.numel() !== 11)
      throw new Error("Invalid model configuration");
    const [
      version,
      size,
      field,
      width,
      heads,
      torsoLayers,
      policyLayers,
      history,
      quantiles,
      tokenWidth,
      seed,
    ] = config.data;
    if (version !== 1 || (field !== 0 && field !== 1))
      throw new Error("Unsupported model checkpoint");
    // Reject corrupt dimensions before allocating layers. Every attention
    // block alone has four square projections and two dense projections.
    const minBytes =
      4 * (3 * torsoLayers + 2 * policyLayers) * 12 * width * width;
    if (bytes.byteLength < minBytes)
      throw new Error("Checkpoint is too small for its architecture");
    const model = new AlphaTensor({
      size,
      field: field === 1 ? "f2" : "standard",
      width,
      heads,
      torsoLayers,
      policyLayers,
      history,
      quantiles,
      tokenWidth,
      seed,
    });
    for (const t of Object.values(state))
      if (t.dtype !== "float32" || t.data.some((x) => !Number.isFinite(x)))
        throw new RangeError("Invalid checkpoint weights");
    model.network.loadStateDict(state);
    return model;
  }
}
