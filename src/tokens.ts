import {
  canonical,
  checkFactor,
  checkField,
  checkShape,
  integer,
  type Factor,
  type Field,
  type Shape,
} from "./tensor.js";

/** Fixed-size chunks, padded independently for u, v and w. Zero is the padding digit. */
export class ActionCodec {
  readonly alphabet: readonly number[];
  readonly vocab: number;
  readonly chunks: number;
  readonly steps: number;
  private readonly digits: number[][];

  constructor(
    readonly size: number,
    readonly field: Field,
    readonly width = Math.min(size, field === "f2" ? 4 : 2),
  ) {
    checkField(field);
    integer(size, "size");
    integer(width, "token width");
    this.alphabet = field === "f2" ? [0, 1] : [0, 1, -1, 2, -2];
    this.vocab = this.alphabet.length ** width;
    if (this.vocab > 4096)
      throw new RangeError("Token vocabulary exceeds 4096");
    this.chunks = Math.ceil(size / width);
    this.steps = this.chunks * 3;
    this.digits = Array.from({ length: this.vocab }, (_, token) =>
      Array.from(
        { length: width },
        (_, i) =>
          this.alphabet[
            Math.floor(token / this.alphabet.length ** i) % this.alphabet.length
          ],
      ),
    );
  }

  check(shape: Shape) {
    checkShape(shape);
    if (Math.max(...shape) > this.size)
      throw new RangeError("Tensor is larger than the model");
  }

  encode(action: Factor, shape: Shape): number[] {
    this.check(shape);
    checkFactor(action, shape, this.field, true);
    const tokens = Array<number>(this.steps).fill(0);
    for (const [mode, vector] of canonical(action).entries()) {
      for (let i = 0; i < vector.length; i++) {
        const digit = this.alphabet.indexOf(vector[i]);
        if (digit < 0)
          throw new RangeError("Coefficient outside the model alphabet");
        tokens[mode * this.chunks + Math.floor(i / this.width)] +=
          digit * this.alphabet.length ** (i % this.width);
      }
    }
    return tokens;
  }

  /** Check padding and require a nonzero component by the last live chunk. */
  allowed(prefix: readonly number[], token: number, shape: Shape) {
    const mode = Math.floor(prefix.length / this.chunks);
    const start = (prefix.length % this.chunks) * this.width;
    const length = shape[mode] - start;
    if (length <= 0) return token === 0;
    if (length >= this.width + 1) return true;
    if (token >= this.alphabet.length ** length) return false;
    return token !== 0 || prefix.slice(mode * this.chunks).some(Boolean);
  }

  decode(tokens: readonly number[], shape: Shape): Factor {
    this.check(shape);
    if (tokens.length !== this.steps)
      throw new RangeError("Wrong number of action tokens");
    const result: [number[], number[], number[]] = [[], [], []];
    for (let i = 0; i < tokens.length; i++) {
      const token = tokens[i],
        mode = Math.floor(i / this.chunks);
      if (
        !Number.isInteger(token) ||
        token < 0 ||
        token >= this.vocab ||
        !this.allowed(tokens.slice(0, i), token, shape)
      )
        throw new RangeError("Invalid action token");
      result[mode].push(
        ...this.digits[token].slice(
          0,
          Math.max(0, shape[mode] - result[mode].length),
        ),
      );
    }
    return canonical(result);
  }
}
