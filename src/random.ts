/** Local reproducible random stream, shared by sampling, replay and search. */
export class Random {
  private state: number;
  constructor(seed = 1) {
    if (!Number.isSafeInteger(seed))
      throw new RangeError("Expected integer seed");
    this.state = seed >>> 0;
  }

  next() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  }

  int(length: number) {
    if (!Number.isSafeInteger(length) || length < 1)
      throw new RangeError("Empty sampling range");
    return Math.floor(this.next() * length);
  }

  choice<T>(items: readonly T[]): T {
    return items[this.int(items.length)];
  }

  weighted(weights: ArrayLike<number>) {
    let sum = 0;
    for (let i = 0; i < weights.length; i++) {
      const w = weights[i];
      if (!Number.isFinite(w) || w < 0)
        throw new RangeError("Invalid sampling weight");
      sum += w;
    }
    if (!(sum > 0) || !Number.isFinite(sum))
      throw new RangeError("Expected positive total weight");
    let x = sum * this.next();
    for (let i = 0; i < weights.length; i++)
      if ((x -= weights[i]) < 0) return i;
    return weights.length - 1;
  }
}
