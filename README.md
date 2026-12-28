# AlphaTensor TypeScript — Matrix multiplication algorithms

Find, verify and run matrix multiplication algorithms in TypeScript. This independent implementation of [AlphaTensor](https://doi.org/10.1038/s41586-022-05172-4) combines a trainable transformer, Monte Carlo tree search and an exact verifier.

Node.js 20+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/alphatensor-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/alphatensor-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

<a id="try-it-locally"></a>

## Quick start

Run these commands from the repository root.

```sh
npm ci
npm run demo
```

The [discovery example](examples/discover.mjs) finds a seven-product algorithm for 2×2 matrices. It also checks the published 47-product identity for 4×4 binary matrices.

To try the multiplication yourself, save this as `multiply.mjs` in the built checkout and run `node multiply.mjs`.

```ts
import { compile, discover, verify } from "alphatensor-typescript";

const result = discover([2, 2, 2], { maxRank: 7 });
if (result.status === "solved") {
  console.log(verify(result.algorithm));
  // { valid: true, rank: 7, mismatches: 0 }

  const multiply = compile(result.algorithm);
  console.log(multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]));
  // [[19, 22], [43, 50]]
}
```

Run `npm run demo:train` to train a policy from a discovered solution. The [algorithm guide](GUIDE.md) covers search methods and the catalog of 113 published factorizations.

## Verification and attribution

Run `npm run reference` to check all published coefficients and compare 339 matrix products with conventional multiplication.

The scientific reference is Fawzi et al., [Discovering faster matrix multiplication algorithms with reinforcement learning](https://doi.org/10.1038/s41586-022-05172-4), Nature 610, 47–53 (2022). Code is available under [Apache 2.0](LICENSE). The published data carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](NOTICE) for attribution and the data conversion.

[Training example](examples/train.mjs) · [TypeScript usage](examples/usage.ts) · [Verification guide](reference/README.md)
