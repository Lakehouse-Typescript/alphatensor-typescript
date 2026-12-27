# AlphaTensor TypeScript

Discover and run matrix multiplication algorithms on a CPU. This independent implementation of [AlphaTensor](https://doi.org/10.1038/s41586-022-05172-4) combines a trainable transformer, Monte Carlo tree search, and an exact verifier. It also includes a small binary search solver and [113 published factorizations](https://github.com/google-deepmind/alphatensor/tree/1949163da3bef7e3eb268a3ac015fd1c2dbfc767/algorithms).

[Discovery example](examples/discover.mjs) · [Training example](examples/train.mjs) · [TypeScript usage](examples/usage.ts) · [Verification guide](reference/README.md)

## Try it locally

Use Node.js 20 or later. Run these commands from a source checkout.

```sh
npm ci
npm run demo
```

The demo finds a seven-product algorithm for 2×2 matrices, multiplies two matrices, runs a trained policy, and checks the published 47-product identity for 4×4 binary matrices. Each result has a different origin.

| Result | How to reproduce it | What the result establishes |
| --- | --- | --- |
| 2×2, seven products | `discover([2, 2, 2])` | Exact search finds binary factors from the target alone. Sign lifting gives a verified standard-arithmetic algorithm. |
| 2×2, seven products over F₂ | `npm run demo:train` | A small model learns the solution from the first search. After mixed updates and reloading the weights, tree search recovers a valid trajectory. |
| 4×4, 47 products over F₂ | `loadAlgorithm([4, 4, 4], "f2")` | The verifier checks all 4,096 coefficients of the published algorithm. |

A product here means a multiplication between one linear combination of entries of A and one of B. Runtime also depends on additions, memory traffic and the hardware.

## Discover and multiply

The example searches for a product of two 2×2 matrices using seven scalar
multiplications. Check `result.status` before compiling the discovered algorithm.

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

For dimensions `[m, n, p]`, the inputs have shapes m×n and n×p. The result is m×p. Each factor is a triple of vectors `[u, v, w]` with lengths mn, np and pm. The third vector follows the archive's transposed layout. `compile` verifies the identity once and returns a reusable function that emits ordinary row-major output. `compose` combines two algorithms into a block algorithm.

Use `"standard"` for ordinary arithmetic or `"f2"` for arithmetic modulo two. Standard products use JavaScript numbers. Verification checks the exact binary rational value of each coefficient, using integer scaling and a BigInt fallback. The report gives the factor count, the number of mismatched entries and the first mismatch when present. A verified count gives an upper bound on tensor rank.

`multiply` and the function returned by `compile` accept `MatrixInput` values.
Pass nested arrays, typed rows, or a `MatrixView` with `shape: [rows, columns]`
and `get(row, column)`. Coordinate reads preserve the order of transposed
NumPy views and PyTorch tensors. The result is an array of rows.

## Reuse a block algorithm

Compose a 2×2 algorithm with itself to multiply 4×4 matrices. Each of the seven outer products uses seven inner products, for a total of 49. Keep the compiled function for subsequent inputs of the same shape. For custom algorithms, choose coefficients whose products fit exactly in a JavaScript number. `compose` checks this as it builds each block.

```js
import { compile, compose } from "alphatensor-typescript";
import { loadAlgorithm } from "alphatensor-typescript/catalog";

const small = loadAlgorithm([2, 2, 2], "standard");
const block = compose(small, small);
const multiply = compile(block);
const diagonal = [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]];
console.log(block.factors.length); // 49
console.log(multiply(diagonal, diagonal).map((row, i) => row[i])); // [1, 4, 9, 16]
```

## Choose a search method

- **Exact binary search** enumerates low-dimensional extensions of the span of the tensor slices. `exactSearch` tests ranks in increasing order and reports a lower bound and the number of candidate subspaces examined. For a tensor of shape `[a, b, c]`, the solver supports `a*b <= 30` and `a+b <= 16`. The default budget is two million subspaces with up to twelve extra dimensions.
- **Standard arithmetic** uses the binary solver followed by `liftSigns`. It solves parity constraints for signs, then checks the resulting identity in full. A status of `unlifted` leaves the standard rank open.
- **Tree search** accepts any evaluator that returns sampled factors and a value. Supply `evaluate: model.evaluate` for learned proposals or select `engine: "mcts"` for the built-in policy that removes one tensor fiber per proposal. `play` exposes each decision, the visit distribution and final residual. A zero residual completes a solution.

`solved` carries a verified algorithm. `exhausted` confirms coverage of the requested binary rank range. For a wider search, increase the subspace budget after `budget` or allow more tree-search moves after `move-limit`.

## Train a policy

This small experiment learns from self-play and synthetic examples for a length-two binary dot product.

```ts
import { AlphaTensor, Trainer, matrixMultiplicationTensor } from "alphatensor-typescript";

const target = matrixMultiplicationTensor([1, 2, 1], "f2");
const model = new AlphaTensor({ size: 2, field: "f2", width: 8, history: 1 });
const trainer = new Trainer(model, { seed: 1 });
const report = trainer.train(target, {
  limit: 2, steps: 8, playEvery: 2, simulations: 16, samples: 12
});
console.log(report.solved, report.games, report.best?.length);
const restored = AlphaTensor.load(model.save());
```

The network projects a padded residual, the latest rank-one moves and the step index onto three grids. Attention connects pairs of grids along their shared axes. A causal decoder samples chunks of factor entries. Its first position feeds a quantile value head. Training uses visit-weighted cross entropy, quantile Huber loss, AdamW and gradient clipping through [pytorch-typescript](https://www.npmjs.com/package/pytorch-typescript).

The CPU configuration uses a shared feature width, one grid block and one decoder block by default. The library exposes width, heads, layer counts, history, quantiles, token width and seed. The trainer supports signed permutations, reversible basis changes, recent games, reordered solutions and supplied demonstrations. Checkpoints store model weights and configuration in SafeTensors. A new trainer starts fresh optimizer and replay state.

The [included checkpoint](examples/2x2-f2.safetensors) is a local training example for one target. The original study used distributed accelerators for its larger discoveries. See the [reproduction notes](reference/README.md) for the scope and settings of the local experiments.

## Use the published catalog

```ts
import { verify } from "alphatensor-typescript";
import { listAlgorithms, loadAlgorithm } from "alphatensor-typescript/catalog";

console.log(listAlgorithms().length); // 113
console.log(verify(loadAlgorithm([3, 4, 5], "standard")).rank); // 47
console.log(verify(loadAlgorithm([4, 4, 4], "f2")).rank); // 47
```

The Node catalog loads individual compressed JSON records on demand. The main library runs independently of the catalog. The bundled data covers 93 standard and 20 binary identities, including recombinations of smaller algorithms.

## Command line

After `npm run build`, use `node dist/cli.js` from this checkout. An installed package provides the same commands through `alphatensor-ts`.

```sh
node dist/cli.js search 2 --rank 7 --out seven.json
node dist/cli.js verify seven.json
node dist/cli.js multiply seven.json '[[1,2],[3,4]]' '[[5,6],[7,8]]'
node dist/cli.js list --field f2
node dist/cli.js export 3x4x5 | node dist/cli.js verify -
```

Train from a local discovery, then use the saved model in a separate search.

```sh
node dist/cli.js search 2 --field f2 --rank 7 --out binary.json
node dist/cli.js train 2 --field f2 --rank 7 --demo binary.json --out model.safetensors
node dist/cli.js search 2 --model model.safetensors --rank 7 --greedy | node dist/cli.js verify -
```

The CLI returns JSON. Exit code 0 confirms success. For code 1, review the search status or identity comparison. For code 2, check the input and runtime diagnostics.

## Verification and attribution

Run `npm test` and `npm run typecheck` for local development. Run `npm run reference` to check all published coefficients and compare 339 matrix products with conventional multiplication.

The scientific reference is Fawzi et al., [Discovering faster matrix multiplication algorithms with reinforcement learning](https://doi.org/10.1038/s41586-022-05172-4), Nature 610, 47–53 (2022). Code is available under [Apache 2.0](LICENSE). The published data carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](NOTICE) for attribution and the data conversion.
