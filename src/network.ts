import { nn, torch, type Tensor } from "pytorch-typescript";
import { type GameState } from "./game.js";
import { reconstruct } from "./tensor.js";
import { type ActionCodec } from "./tokens.js";

export interface NetworkOptions {
  /** Maximum dimension of any one tensor mode, after zero padding. */
  size: number;
  field: "f2" | "standard";
  width?: number;
  heads?: number;
  torsoLayers?: number;
  policyLayers?: number;
  history?: number;
  quantiles?: number;
  tokenWidth?: number;
  seed?: number;
}

export type NetworkConfig = Required<NetworkOptions>;

// A.1. Pre-normalized attention followed by a residual feed-forward block.
class Attention extends nn.Module {
  private queryNorm: nn.LayerNorm;
  private sourceNorm: nn.LayerNorm;
  private q: nn.Linear;
  private k: nn.Linear;
  private v: nn.Linear;
  private output: nn.Linear;
  private dense: nn.Sequential;

  constructor(
    private width: number,
    private heads: number,
    private causal = false,
  ) {
    super();
    this.queryNorm = new nn.LayerNorm(width);
    this.sourceNorm = new nn.LayerNorm(width);
    this.q = new nn.Linear(width, width);
    this.k = new nn.Linear(width, width);
    this.v = new nn.Linear(width, width);
    this.output = new nn.Linear(width, width);
    this.dense = new nn.Sequential(
      new nn.LayerNorm(width),
      new nn.Linear(width, 4 * width),
      new nn.GELU(),
      new nn.Linear(4 * width, width),
    );
  }

  forward(x: Tensor, source = x): Tensor {
    const [batch, steps] = x.shape;
    const project = (linear: nn.Linear, input: Tensor) =>
      linear
        .forward(input)
        .reshape(batch, input.size(1), this.heads, this.width / this.heads)
        .transpose(1, 2);
    const src = this.sourceNorm.forward(source);
    const attended = nn.functional.scaledDotProductAttention(
      project(this.q, this.queryNorm.forward(x)),
      project(this.k, src),
      project(this.v, src),
      { isCausal: this.causal },
    );
    const y = x.add(
      this.output.forward(
        attended.transpose(1, 2).reshape(batch, steps, this.width),
      ),
    );
    return y.add(this.dense.forward(y));
  }
}

class AttentiveModes extends nn.Module {
  private uv: Attention;
  private vw: Attention;
  private wu: Attention;

  constructor({ width, heads }: NetworkConfig) {
    super();
    this.uv = new Attention(width, heads);
    this.vw = new Attention(width, heads);
    this.wu = new Attention(width, heads);
  }

  // A.2. Align each pair along its shared index, attending over the other two.
  forward(input: Tensor): Tensor {
    const [batch, , s, , c] = input.shape;
    const grids = [0, 1, 2].map((i) => input.select(1, i));
    const pair = (i: number, j: number, layer: Attention) => {
      const joined = torch
        .cat([grids[i], grids[j].transpose(1, 2)], 2)
        .reshape(batch * s, 2 * s, c);
      const result = layer.forward(joined).reshape(batch, s, 2 * s, c);
      grids[i] = result.slice(2, 0, s);
      grids[j] = result.slice(2, s).transpose(1, 2);
    };
    pair(0, 1, this.uv);
    pair(2, 0, this.vw);
    pair(1, 2, this.wu);
    return torch.stack(grids, 1);
  }
}

class DecoderLayer extends nn.Module {
  private self: Attention;
  private cross: Attention;

  constructor({ width, heads }: NetworkConfig) {
    super();
    this.self = new Attention(width, heads, true);
    this.cross = new Attention(width, heads);
  }

  forward(input: Tensor, memory: Tensor): Tensor {
    return this.cross.forward(this.self.forward(input), memory);
  }
}

/** A.3–A.7. Torso, causal action decoder and value MLP share one parameter tree. */
export class Network extends nn.Module {
  private scalar: nn.Linear;
  private uv: nn.Linear;
  private wu: nn.Linear;
  private vw: nn.Linear;
  private modes: nn.Sequential;
  private tokens: nn.Embedding;
  private positions: nn.Parameter;
  private decoder: nn.Sequential;
  private logits: nn.Linear;
  private value: nn.Sequential;

  constructor(
    readonly config: NetworkConfig,
    readonly codec: ActionCodec,
  ) {
    super();
    const { size, width, history, torsoLayers, policyLayers, quantiles } =
      config;
    const input = (history + 1) * size + 1;
    this.scalar = new nn.Linear(1, 3 * size * size);
    this.uv = new nn.Linear(input, width);
    this.wu = new nn.Linear(input, width);
    this.vw = new nn.Linear(input, width);
    this.modes = new nn.Sequential(
      ...Array.from({ length: torsoLayers }, () => new AttentiveModes(config)),
    );
    this.tokens = new nn.Embedding(codec.vocab + 1, width);
    this.positions = new nn.Parameter(
      torch.randn([codec.steps, width]).mul(0.1),
    );
    this.decoder = new nn.Sequential(
      ...Array.from({ length: policyLayers }, () => new DecoderLayer(config)),
    );
    this.logits = new nn.Linear(width, codec.vocab);
    this.value = new nn.Sequential(
      new nn.Linear(width, width),
      new nn.ReLU(),
      new nn.Linear(width, width),
      new nn.ReLU(),
      new nn.Linear(width, width),
      new nn.ReLU(),
      new nn.Linear(width, quantiles),
    );
  }

  forward(input: Tensor, times: Tensor) {
    const { size: s, width } = this.config;
    const batch = input.size(0);
    const scalar = this.scalar.forward(times).reshape(batch, 3, s, s, 1);
    const grid = (mode: number, linear: nn.Linear, axes: number[]) => {
      const values = input.permute([0, ...axes, 1]).reshape(batch, s, s, -1);
      return linear.forward(torch.cat([values, scalar.select(1, mode)], 3));
    };
    const grids = torch.stack(
      [
        grid(0, this.uv, [2, 3, 4]),
        grid(1, this.wu, [4, 2, 3]),
        grid(2, this.vw, [3, 4, 2]),
      ],
      1,
    );
    return this.modes
      .forward(grids)
      .transpose(1, 2)
      .reshape(batch, 3 * s * s, width);
  }

  encode(states: readonly GameState[]) {
    const { size: s, history, field } = this.config;
    const data = new Float32Array(states.length * (history + 1) * s ** 3);
    const times = states.map(({ residual, history: past }, i) => {
      if (residual.field !== field)
        throw new RangeError("Model arithmetic mismatch");
      this.codec.check(residual.shape);
      const [a, b, c] = residual.shape;
      for (let h = 0; h <= Math.min(history, past.length); h++) {
        const t =
          h === 0
            ? residual
            : reconstruct(residual.shape, field, [past[past.length - h]]);
        const offset = (i * (history + 1) + h) * s ** 3;
        for (let x = 0; x < a; x++)
          for (let y = 0; y < b; y++) {
            const source = (x * b + y) * c;
            data.set(
              t.data.subarray(source, source + c),
              offset + (x * s + y) * s,
            );
          }
      }
      return [past.length];
    });
    return this.forward(
      torch.tensor(data).reshape(states.length, history + 1, s, s, s),
      torch.tensor(times),
    );
  }

  decode(memory: Tensor, prefixes: readonly (readonly number[])[]) {
    // The first embedding is independent of the target action. The causal mask
    // prevents later teacher-forced tokens from leaking into earlier predictions.
    const shifted = torch.tensor(
      prefixes.map((p) => [this.codec.vocab, ...p]),
      { dtype: "int32" },
    );
    let x = this.tokens
      .forward(shifted)
      .add(this.positions.slice(0, 0, shifted.size(1)));
    for (const layer of this.decoder.layers) x = layer.forward(x, memory);
    return {
      logits: this.logits.forward(x.relu()),
      quantiles: this.value.forward(x.select(1, 0)),
    };
  }
}
